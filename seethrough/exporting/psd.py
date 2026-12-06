import os
import os.path as osp
import logging
import cv2
import numpy as np
from PIL import Image
from utils.cv import smart_resize
from utils.io_utils import save_psd, dict2json
logger = logging.getLogger("seethrough.export")

def dump_psd_outputs(tag2pinfo, frame_size, psd_savep):
    # 图层顺序 = 传入 dict 的顺序(调用方负责:一次性管线按深度中位数远→近,
    # 按需导出按清单顺序——用户查看器「保存」调整过的 z 序由此生效)。
    part_dict_list = list(tag2pinfo.values())
    psd_depth_savep = osp.splitext(psd_savep)[0] + '_depth.psd'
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
    '''把推理结果缩放到导出画布(预乘 alpha 缩放,避免透明边缘颜色污染)。

    放大用 Lanczos4(大倍率下比双线性更锐利、透明边缘更干净),缩小用 Area;
    只作用于导出路径,推理输入缩放保持默认。'''
    h, w = fullpage.shape[:2]
    if not export_size or export_size <= 0 or (h, w) == (export_size, export_size):
        return layers, fullpage
    if export_size >= 4096:
        logger.info(f'[export] 画布 {export_size}: 每层约 {export_size * export_size * 4 / 2**20:.0f} MB,'
                    f'PSD 体积与导出耗时明显增加,建议预留充足内存(≥32 GB)')

    def rs(img):
        a = img[..., 3:].astype(np.float32) / 255.0
        prem = np.concatenate([img[..., :3].astype(np.float32) * a, a], axis=2)
        prem = smart_resize(prem, (export_size, export_size),
                            upscale_interpolation=cv2.INTER_LANCZOS4,
                            downscale_interpolation=cv2.INTER_AREA)
        a2 = prem[..., 3:]
        rgb = prem[..., :3] / np.clip(a2, 1e-6, None)
        # Lanczos 振铃会让预乘 alpha 越过 [0,1](实测硬边缘下冲到 -0.098),
        # 不 clip 直接转 uint8 会回绕(负值变 232 级别的伪透明/伪不透明)
        return np.concatenate([rgb.clip(0, 255), (a2 * 255.0).clip(0, 255)], axis=2).astype(np.uint8)

    layers = {tag: rs(img) for tag, img in layers.items()}
    fullpage = rs(fullpage)
    logger.info(f'[export] 画布 {w}x{h} -> {export_size}x{export_size}')
    return layers, fullpage

