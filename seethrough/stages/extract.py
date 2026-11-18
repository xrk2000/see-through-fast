import os
import os.path as osp
import logging
import numpy as np
import cv2
import torch
from PIL import Image
from utils.cv import center_square_pad_resize, img_alpha_blending, smart_resize, validate_resolution
from utils.torch_utils import seed_everything
from .tags import VALID_BODY_PARTS_V2, BODY_TAG_LIST, HEAD_TAG_LIST, COMPOSE_LIST
logger = logging.getLogger("seethrough.stages")

from utils.torchcv import cluster_inpaint_part

def collect_parts(layers, depths, depth_meta, min_width=64):
    '''等价于上游 load_parts():从内存图层/深度构建部件列表'''
    part_dict_list = []
    part_id = 0
    min_sz = 12

    for tag, img in layers.items():
        depth_u8 = depths.get(tag, None)
        if depth_u8 is None:
            continue
        mask = img[..., -1] > 10
        p_test = max(img.shape[:2]) // 10
        if np.sum(mask[:-p_test, :-p_test]) <= 4:
            continue

        xyxy = cv2.boundingRect(cv2.findNonZero(mask.astype(np.uint8)))
        xyxy = np.array(xyxy)
        h, w = xyxy[2:]
        xyxy[2] += xyxy[0]
        xyxy[3] += xyxy[1]
        p = min_width - w
        if p > 0:
            if xyxy[0] >= p:
                xyxy[0] -= p
            else:
                xyxy[2] += p
        p = min_sz - h
        if p > 0:
            if xyxy[1] >= p:
                xyxy[1] -= p
            else:
                xyxy[3] += p

        x1, y1, x2, y2 = xyxy
        mask_c = mask[y1: y2, x1: x2].copy()
        img_c = img[y1: y2, x1: x2].copy()
        depth_c = depth_u8[y1: y2, x1: x2].copy()

        depth = np.array(depth_c, dtype=np.float32) / 255
        meta = depth_meta.get(tag, {})
        if 'depth_max' in meta:
            dmax, dmin = meta['depth_max'], meta['depth_min']
            depth = depth * (dmax - dmin) + dmin

        part_dict_list.append({
            'img': img_c, 'depth': depth,
            'xyxy': [int(x1), int(y1), int(x2), int(y2)],
            'mask': mask_c, 'tag': tag, 'part_id': part_id
        })
        part_id += 1

    return part_dict_list


def label_lr_split(labels, stats, id1, id2):
    label1 = (labels == id1).astype(np.uint8) * 255
    label2 = (labels == id2).astype(np.uint8) * 255

    stats1, stats2 = stats[id1], stats[id2]

    x1 = stats[id1][0] + stats[id1][2] / 2
    x2 = stats[id2][0] + stats[id2][2] / 2

    if x2 < x1:
        return label2, label1, stats2, stats1
    else:
        return label1, label2, stats1, stats2


def process_cuts(img, depth, src_xyxy, tgt_bbox, p=5, mask=None):
    tx1, ty1, tx2, ty2 = tgt_bbox[:4]
    tx2 += tx1
    ty2 += ty1
    img = img[ty1: ty2, tx1: tx2].copy()
    depth = depth[ty1: ty2, tx1: tx2]

    depth_median = 1
    if mask is not None:
        mask = (mask[ty1: ty2, tx1: tx2].copy() > 15).astype(np.uint8)
        ksize = 1
        element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ksize + 1, 2 * ksize + 1), (ksize, ksize))
        mask = cv2.dilate(mask, element)
        img[..., -1] *= mask
        depth = 1 - (1 - depth) * mask
        if np.any(mask):
            depth_median = np.median(depth[mask])

    fxyxy = [tx1 + src_xyxy[0], ty1 + src_xyxy[1], tx2 + src_xyxy[0], ty2 + src_xyxy[1]]

    return img, depth, fxyxy, depth_median


def part_lr_split(tag, part_info):
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        part_info['mask'].astype(np.uint8) * 255, connectivity=8)
    tag2pinfo = {}
    if len(stats) > 2:
        stats = np.array(stats)
        stats_order = np.argsort(stats[..., -1])[::-1][1:]
        arml_mask, armr_mask, statsl, statsr = label_lr_split(labels, stats, stats_order[0], stats_order[1])
        depth_median = part_info.get('depth_median', 1)

        img, depth, xyxy, depth_median = process_cuts(part_info['img'], part_info['depth'], part_info['xyxy'], statsl, mask=arml_mask)
        tag2pinfo[f'{tag}-r'] = {'img': img, 'xyxy': xyxy, 'depth': depth, 'depth_median': depth_median, 'tag': f'{tag}-r'}

        img, depth, xyxy, depth_median = process_cuts(part_info['img'], part_info['depth'], part_info['xyxy'], statsr, mask=armr_mask)
        tag2pinfo[f'{tag}-l'] = {'img': img, 'xyxy': xyxy, 'depth': depth, 'depth_median': depth_median, 'tag': f'{tag}-l'}
    else:
        tag2pinfo[tag] = part_info
    return tag2pinfo


def tag_lr_split(tag: str, tag2pinfo):
    if tag in tag2pinfo:
        part_info = tag2pinfo.pop(tag)
        tag2pinfo.update(part_lr_split(tag, part_info))


def save_part_inmem(tag, part_dict, crop=True):
    '''等价于上游 save_part(save_to_disk=False)'''
    img = part_dict.pop('img')
    if 'mask' in part_dict:
        part_dict.pop('mask')

    depth = part_dict.pop('depth')
    mask = img[..., -1] > 10
    depth_median = float(np.median(depth[mask])) if np.any(mask) else 1.0  # 借鉴节点:空 mask 守卫

    if crop:
        xywh = cv2.boundingRect(cv2.findNonZero(mask.astype(np.uint8)))
        xyxy = np.array(xywh).copy()
        xyxy[2] += xyxy[0]
        xyxy[3] += xyxy[1]
        depth = depth[xyxy[1]: xyxy[3], xyxy[0]: xyxy[2]]
        img = img[xyxy[1]: xyxy[3], xyxy[0]: xyxy[2]]

        x1, y1, x2, y2 = part_dict['xyxy']
        part_dict['xyxy'] = [x1 + xyxy[0], y1 + xyxy[1], x1 + xyxy[2], y1 + xyxy[3]]

    depth = np.clip(depth, 0, 1) * 255
    depth = np.round(depth).astype(np.uint8)

    part_dict['depth_median'] = depth_median
    part_dict['tag'] = tag
    part_dict['img'] = img
    part_dict['depth'] = depth
    return part_dict


def further_extract(layers, depths, depth_meta, fullpage, tblr_split=True, progress_cb=None):
    def _cb(pct, note):
        if progress_cb:
            try:
                progress_cb(pct, note)
            except Exception:
                pass

    _cb(72, '收集部件')
    part_dict_list = collect_parts(layers, depths, depth_meta)
    _cb(74, f'{len(part_dict_list)} 个部件')

    tag2pinfo = {}
    for pinfo in part_dict_list:
        tag = pinfo['tag']
        tag2pinfo[tag] = pinfo

    # v2 遗留路径:合并的 eyes 拆左右眼 + 左右眉
    if 'eyes' in tag2pinfo:
        part_info = tag2pinfo.pop('eyes')
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            part_info['mask'].astype(np.uint8) * 255, connectivity=8)
        if len(stats) > 2:
            stats = np.array(stats)
            if len(stats[..., -1]) >= 5:
                stats_order = np.argsort(stats[..., -1])[::-1][1:]
                eyel_mask, eyer_mask, statsl, statsr = label_lr_split(labels, stats, stats_order[0], stats_order[1])
                img, depth, xyxy, _ = process_cuts(part_info['img'], part_info['depth'], part_info['xyxy'], statsl)
                tag2pinfo['eyer'] = {'img': img, 'xyxy': xyxy, 'depth': depth}
                img, depth, xyxy, _ = process_cuts(part_info['img'], part_info['depth'], part_info['xyxy'], statsr)
                tag2pinfo['eyel'] = {'img': img, 'xyxy': xyxy, 'depth': depth}

                browl_mask, browr_mask, statsl, statsr = label_lr_split(labels, stats, stats_order[2], stats_order[3])
                img, depth, xyxy, _ = process_cuts(part_info['img'], part_info['depth'], part_info['xyxy'], statsl)
                tag2pinfo['browr'] = {'img': img, 'xyxy': xyxy, 'depth': depth}
                img, depth, xyxy, _ = process_cuts(part_info['img'], part_info['depth'], part_info['xyxy'], statsr)
                tag2pinfo['browl'] = {'img': img, 'xyxy': xyxy, 'depth': depth}
        else:
            tag2pinfo['eyes'] = part_info

    if tblr_split:
        _cb(75, '左右拆分(手/眼/眉/耳)')
        tag_lr_split('handwear', tag2pinfo)

        eyetags_v3 = ['eyewhite', 'irides', 'eyelash', 'eyebrow']
        for tag in eyetags_v3:
            tag_lr_split(tag, tag2pinfo)

        tag_lr_split('ears', tag2pinfo)

        if 'hair' in tag2pinfo:
            _cb(78, '头发前后拆分(LaMa 补全)')
            part_info = tag2pinfo.pop('hair')
            try:
                parts = cluster_inpaint_part(**part_info)
            except Exception as e:
                # 借鉴 ComfyUI-See-through:LaMa 失败时回退 OpenCV 补全
                logger.info(f'[warn] LaMa hair split failed ({e}), fallback to cv2 inpaint')
                parts = cluster_inpaint_part(inpaint='cv2', **part_info)
            _cb(84, '头发前后分层')
            parts.sort(key=lambda x: x['depth_median'])
            tag2pinfo['hairf'] = parts[0]
            tag2pinfo['hairb'] = parts[1]

    # 鼻/嘴颜色恢复为原图
    _cb(86, '鼻/嘴颜色还原')
    if 'nose' in tag2pinfo:
        xyxy = tag2pinfo['nose']['xyxy']
        tag2pinfo['nose']['img'][..., :3] = fullpage[xyxy[1]: xyxy[3], xyxy[0]: xyxy[2], :3]

    if 'mouth' in tag2pinfo:
        xyxy = tag2pinfo['mouth']['xyxy']
        tag2pinfo['mouth']['img'][..., :3] = fullpage[xyxy[1]: xyxy[3], xyxy[0]: xyxy[2], :3]

    part_dict_list = []
    _cb(88, '计算部件深度序')
    for t in list(tag2pinfo.keys()):
        part_dict = save_part_inmem(t, tag2pinfo[t])
        tag2pinfo[t] = part_dict
        part_dict_list.append(part_dict)

    # 五官深度序微调(与上游一致;eyel/eyer 仅 v2 合成眼睛路径存在,借鉴节点保证其位于脸前)
    _cb(90, '五官深度微调')
    if 'face' in tag2pinfo:
        for t in ['nose', 'mouth', 'eyes', 'eyel', 'eyer']:
            if t in tag2pinfo:
                if tag2pinfo[t]['depth_median'] > tag2pinfo['face']['depth_median']:
                    tag2pinfo[t]['depth_median'] = tag2pinfo['face']['depth_median'] - 0.001
        for t in ['earr', 'earl', 'ears']:
            if t in tag2pinfo:
                tag2pinfo[t]['depth_median'] = tag2pinfo['face']['depth_median'] + 0.001

    return tag2pinfo

