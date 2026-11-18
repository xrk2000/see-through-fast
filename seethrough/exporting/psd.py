import os
import os.path as osp
import logging
import numpy as np
from PIL import Image
from utils.cv import smart_resize
from utils.io_utils import save_psd, dict2json
logger = logging.getLogger("seethrough.export")

def dump_psd_outputs(tag2pinfo, frame_size, psd_savep):
    part_dict_list = list(tag2pinfo.values())
    psd_depth_savep = osp.splitext(psd_savep)[0] + '_depth.psd'
    part_dict_list.sort(key=lambda x: x['depth_median'], reverse=True)
    save_psd(psd_savep, part_dict_list, frame_size[0], frame_size[1])
    save_psd(psd_depth_savep, part_dict_list, frame_size[0], frame_size[1], mode='L', img_key='depth')
    for pdict in tag2pinfo.values():
        for k in {'img', 'depth', 'mask'}:
            if k in pdict:
                pdict.pop(k)
    dict2json({'parts': tag2pinfo, 'frame_size': list(frame_size)}, psd_savep + '.json')


def save_intermediates(out_dir, layers, depths, depth_meta, fullpage, blended):
    os.makedirs(out_dir, exist_ok=True)
    Image.fromarray(fullpage).save(osp.join(out_dir, 'src_img.png'))
    for tag, img in layers.items():
        Image.fromarray(img).save(osp.join(out_dir, f'{tag}.png'))
    for tag, d in depths.items():
        Image.fromarray(d).save(osp.join(out_dir, f'{tag}_depth.png'))
    if blended is not None:
        Image.fromarray(blended).save(osp.join(out_dir, 'reconstruction.png'))
    dict2json({'parts': {t: depth_meta.get(t, {}) for t in depths},
               'frame_size': [fullpage.shape[0], fullpage.shape[1]]},
              osp.join(out_dir, 'info.json'))


def export_resize(layers, fullpage, export_size):
    '''把推理结果缩放到导出画布(预乘 alpha 缩放,避免透明边缘颜色污染)'''
    h, w = fullpage.shape[:2]
    if not export_size or export_size <= 0 or (h, w) == (export_size, export_size):
        return layers, fullpage

    def rs(img):
        a = img[..., 3:].astype(np.float32) / 255.0
        prem = np.concatenate([img[..., :3].astype(np.float32) * a, a], axis=2)
        prem = smart_resize(prem, (export_size, export_size))
        a2 = prem[..., 3:]
        rgb = prem[..., :3] / np.clip(a2, 1e-6, None)
        return np.concatenate([rgb.clip(0, 255), a2 * 255.0], axis=2).astype(np.uint8)

    layers = {tag: rs(img) for tag, img in layers.items()}
    fullpage = rs(fullpage)
    logger.info(f'[export] 画布 {w}x{h} -> {export_size}x{export_size}')
    return layers, fullpage

