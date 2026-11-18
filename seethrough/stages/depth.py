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

def run_depth(pipe, layers, fullpage, resolution=768, num_inference_steps=-1, seed=42,
              normalize_depth=False, disable_progressbar=False, return_blend=False):
    pipe.set_progress_bar_config(disable=disable_progressbar)

    src_h, src_w = fullpage.shape[:2]
    if isinstance(resolution, int) and resolution == -1:
        resolution = [src_h, src_w]
    resolution = validate_resolution(resolution)
    src_rescaled = resolution[0] != src_h or resolution[1] != src_w

    img_list = []
    exist_list = []
    empty_array = np.zeros((src_h, src_w, 4), dtype=np.uint8)
    blended_alpha = np.zeros((src_h, src_w), dtype=np.float32)

    for tag in VALID_BODY_PARTS_V2:
        if tag in layers:
            exist_list.append(True)
            tag_arr = layers[tag].copy()
            tag_arr[..., -1][tag_arr[..., -1] < 15] = 0
            img_list.append(tag_arr)
        else:
            img_list.append(empty_array)
            exist_list.append(False)

    compose_dict = {}
    for c, clist in COMPOSE_LIST.items():
        imlist = []
        taglist = []
        for tag in clist:
            if tag in layers:
                tag_arr = layers[tag].copy()
                tag_arr[..., -1][tag_arr[..., -1] < 15] = 0
                imlist.append(tag_arr)
                taglist.append(tag)
        if len(imlist) > 0:
            img = img_alpha_blending(imlist, premultiplied=False)
            img_list[VALID_BODY_PARTS_V2.index(c)] = img
            compose_dict[c] = {'taglist': taglist, 'imlist': imlist}

    for img in img_list:
        blended_alpha += img[..., -1].astype(np.float32) / 255

    blended_alpha = np.clip(blended_alpha, 0, 1) * 255
    blended_alpha = blended_alpha.astype(np.uint8)
    fullpage[..., -1] = blended_alpha
    img_list.append(fullpage)

    img_list_input = img_list
    if src_rescaled:
        img_list_input = [smart_resize(img, resolution) for img in img_list]

    seed_everything(seed)
    pipe_out = pipe(
        color_map=None,
        img_list=img_list_input,
        denoising_steps=num_inference_steps
    )
    depth_pred = pipe_out.depth_tensor.to(device='cpu', dtype=torch.float32).numpy()
    if depth_pred.ndim == 4 and depth_pred.shape[1] == 1:
        depth_pred = depth_pred[:, 0]
    if src_rescaled:
        depth_pred = [smart_resize(d, (src_h, src_w)) for d in depth_pred]

    blended = None
    if return_blend:
        drawables = [{'img': img, 'depth': depth} for img, depth in zip(img_list, depth_pred)][:-1]
        blended = img_alpha_blending(drawables, premultiplied=False)

    depths = {}
    depth_meta = {}
    for ii, depth in enumerate(depth_pred[:-1]):
        if normalize_depth:
            depth_max, depth_min = depth.max(), depth.min()
            depth = np.clip((depth - depth_min) / (depth_max - depth_min + 1e-7) * 255, 0, 255).astype(np.uint8)
        else:
            depth = (np.clip(depth, 0, 1) * 255).astype(np.uint8)
        tag = VALID_BODY_PARTS_V2[ii]

        if tag in compose_dict:
            # 与上游一致(注意:上游 blended_alpha>256 对 uint8 恒 False,补全分支不生效,保持原样)
            mask = blended_alpha > 256
            for t, im in zip(compose_dict[tag]['taglist'][::-1], compose_dict[tag]['imlist'][::-1]):
                mask_local = im[..., -1] > 15
                mask_invis = np.bitwise_and(mask, mask_local)
                depth_local = np.full((src_h, src_w), fill_value=255, dtype=np.uint8)
                depth_local[mask_local] = depth[mask_local]
                if np.any(mask_invis):
                    depth_local[mask_invis] = np.median(depth[np.bitwise_and(mask_local, np.bitwise_not(mask_invis))])
                mask = np.bitwise_or(mask, mask_local)

                depths[t] = depth_local
                if normalize_depth:
                    depth_meta[t] = {'depth_max': float(depth_max), 'depth_min': float(depth_min)}
            continue

        depths[tag] = depth
        if normalize_depth:
            depth_meta[tag] = {'depth_max': float(depth_max), 'depth_min': float(depth_min)}

    return depths, depth_meta, blended

