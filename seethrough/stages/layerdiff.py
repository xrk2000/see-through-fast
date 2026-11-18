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

import math


def head_crop_box(head_alpha, source_shape, scale, pad_pos):
    """Map the predicted face-like head mask to an accessory-inclusive source ROI.

    The body model's head mask often excludes hats, ribbons and ears. Allow half
    a head width on each side and half a head height above, with 20% below.
    Clamp each edge independently so touching one edge never removes the margin
    at the opposite edge. Return None for empty masks or boxes outside the image.
    """
    nz = cv2.findNonZero((head_alpha > 15).astype(np.uint8))
    if nz is None:
        return None
    x, y, w, h = cv2.boundingRect(nz)
    x, y = x * scale - pad_pos[0], y * scale - pad_pos[1]
    w, h = w * scale, h * scale
    height, width = source_shape[:2]
    # Reject padding-only detections before expanding their bounds.
    if x + w <= 0 or y + h <= 0 or x >= width or y >= height:
        return None
    x1 = max(0, math.floor(x - w * 0.5))
    y1 = max(0, math.floor(y - h * 0.5))
    x2 = min(width, math.ceil(x + w * 1.5))
    y2 = min(height, math.ceil(y + h * 1.2))
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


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

        # The body head mask is usually a face/scalp mask, not a hat/ear mask.
        head_tag_list = HEAD_TAG_LIST
        crop_box = head_crop_box(head_img[..., -1], input_img.shape, scale, pad_pos)
        if crop_box is None:
            logger.info('[warn] head mask empty or outside image, skip head-stage inference')
        else:
            hx1, hy1, hx2, hy2 = crop_box
            input_head = input_img[hy1:hy2, hx1:hx2]
            logger.info('[head] source crop xyxy=%s', crop_box)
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

            # Unpad in the head prediction's coordinate system, then resize to
            # the exact destination rectangle. Never mix head padding with the
            # full-page scale or assume integer-rounded widths still match.
            head_ratio = resolution / head_pad_size[0]
            px1 = max(0, math.floor(head_pad_pos[0] * head_ratio))
            py1 = max(0, math.floor(head_pad_pos[1] * head_ratio))
            px2 = min(resolution, math.ceil((head_pad_pos[0] + iw) * head_ratio))
            py2 = min(resolution, math.ceil((head_pad_pos[1] + ih) * head_ratio))
            tx1 = max(0, math.floor((hx1 + pad_pos[0]) / scale))
            ty1 = max(0, math.floor((hy1 + pad_pos[1]) / scale))
            tx2 = min(resolution, math.ceil((hx2 + pad_pos[0]) / scale))
            ty2 = min(resolution, math.ceil((hy2 + pad_pos[1]) / scale))

            for rst, tag in zip(pipeline_output.images, head_tag_list):
                rst = smart_resize(rst[py1:py2, px1:px2], (ty2 - ty1, tx2 - tx1))
                full = canvas.copy()
                full[ty1:ty2, tx1:tx2] = rst
                layers[tag] = full

    else:
        raise ValueError(f'Unsupported tag version: {tag_version}')

    return layers, fullpage

