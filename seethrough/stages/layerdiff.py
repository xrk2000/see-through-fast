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

def run_layerdiff(pipe, input_img, resolution=1280, num_inference_steps=30, seed=42, disable_progressbar=False):
    pipe.set_progress_bar_config(disable=disable_progressbar)

    fullpage, pad_size, pad_pos = center_square_pad_resize(input_img, resolution, return_pad_info=True)
    scale = pad_size[0] / resolution
    rng = torch.Generator(device=pipe.device).manual_seed(seed)

    tag_version = pipe.unet.get_tag_version()
    layers = {}

    if tag_version == 'v2':
        pipeline_output = pipe(
            strength=1.0,
            num_inference_steps=num_inference_steps,
            batch_size=1,
            generator=rng,
            guidance_scale=1.0,
            prompt=VALID_BODY_PARTS_V2,
            negative_prompt='',
            fullpage=fullpage
        )
        for rst, tag in zip(pipeline_output.images, VALID_BODY_PARTS_V2):
            layers[tag] = rst

    elif tag_version == 'v3':

        def _crop_head(img, xywh):
            x, y, w, h = xywh
            ih, iw = img.shape[:2]
            x1 = x
            y1 = y
            x2 = x + w
            y2 = y + h
            if w < iw // 2:
                px = min(iw - x - w, x, w // 5)
                x1 = min(max(x - px, 0), iw)
                x2 = min(max(x + w + px, 0), iw)
            if h < ih // 2:
                py = min(ih - y - h, y, h // 5)
                y2 = min(max(y + h + py, 0), ih)
                y1 = min(max(y - py, 0), ih)
            return img[y1: y2, x1: x2], (x1, y1, x2, y2)

        # --- 第一遍:身体 13 部位 ---
        pipeline_output = pipe(
            strength=1.0,
            num_inference_steps=num_inference_steps,
            batch_size=1,
            generator=rng,
            guidance_scale=1.0,
            prompt=BODY_TAG_LIST,
            negative_prompt='',
            fullpage=fullpage,
            group_index=0
        )
        images = pipeline_output.images
        for rst, tag in zip(images, BODY_TAG_LIST):
            layers[tag] = rst
        head_img = images[2]

        # --- 头部裁剪(与上游一致;借鉴 ComfyUI-See-through 增加 bbox 空守卫) ---
        head_tag_list = HEAD_TAG_LIST
        head_nz = cv2.findNonZero((head_img[..., -1] > 15).astype(np.uint8))
        if head_nz is None:
            logger.info('[warn] head mask empty, skip head-stage inference')
        else:
            hx0, hy0, hw, hh = cv2.boundingRect(head_nz)

            hx = int(hx0 * scale) - pad_pos[0]
            hy = int(hy0 * scale) - pad_pos[1]
            hw = int(hw * scale)
            hh = int(hh * scale)
            input_head, (hx1, hy1, hx2, hy2) = _crop_head(input_img, [hx, hy, hw, hh])
            hx1 = int(hx1 / scale + pad_pos[0] / scale)
            hy1 = int(hy1 / scale + pad_pos[1] / scale)
            ih, iw = input_head.shape[:2]
            input_head, head_pad_size, head_pad_pos = center_square_pad_resize(input_head, resolution, return_pad_info=True)

            # --- 第二遍:头部 11 部件 ---
            pipeline_output = pipe(
                strength=1.0,
                num_inference_steps=num_inference_steps,
                batch_size=1,
                generator=rng,
                guidance_scale=1.0,
                prompt=head_tag_list,
                negative_prompt='',
                fullpage=input_head,
                group_index=1
            )
            canvas = np.zeros((resolution, resolution, 4), dtype=np.uint8)

            py1, py2, px1, px2 = (np.array([head_pad_pos[1], head_pad_pos[1] + ih,
                                            head_pad_pos[0], head_pad_pos[0] + iw]) / scale).astype(np.int64)
            scale_size = (int(head_pad_size[0] / scale), int(head_pad_size[1] / scale))

            for rst, tag in zip(pipeline_output.images, head_tag_list):
                rst = smart_resize(rst, scale_size)[py1: py2, px1: px2]
                full = canvas.copy()
                full[hy1: hy1 + rst.shape[0], hx1: hx1 + rst.shape[1]] = rst
                layers[tag] = full

    else:
        raise ValueError(f'Unsupported tag version: {tag_version}')

    return layers, fullpage

