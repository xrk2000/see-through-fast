'''Trimmed CV helpers for See-through inference (no pycocotools dependency).'''
import math
from typing import List, Tuple, Union

import cv2
import numpy as np
from PIL import Image


def bbox_intersection(xyxy, xyxy2):
    x1, y1, x2, y2 = xyxy2
    dx1, dy1, dx2, dy2 = xyxy
    ix1, ix2 = max(x1, dx1), min(x2, dx2)
    iy1, iy2 = max(y1, dy1), min(y2, dy2)
    if ix2 >= ix1 and iy2 >= iy1:
        return [ix1, iy1, ix2, iy2]
    return None


def smart_resize(src: np.ndarray, target_size, upscale_interpolation=cv2.INTER_LINEAR, downscale_interpolation=cv2.INTER_AREA):
    h, w = src.shape[:2]
    th, tw = target_size
    if th == h and tw == w:
        return src.copy()
    if th * tw < h * w:
        interpolation = downscale_interpolation
    else:
        interpolation = upscale_interpolation
    return cv2.resize(src, (tw, th), interpolation=interpolation)


def validate_resolution(resolution: Union[str, Tuple, int], div=-1) -> List:
    if isinstance(resolution, str):
        resolution = [int(r.strip()) for r in resolution.split(',')]
    elif isinstance(resolution, int):
        resolution = [resolution, resolution]
    elif isinstance(resolution, (Tuple, List)):
        resolution = list(resolution)[:2]

    reso_out = []
    for res in resolution:
        if div > 0 and res % div != 0:
            res = math.ceil(res / div) * div
        reso_out.append(res)
    return reso_out


def center_square_pad_resize(img: np.ndarray, target_size, pad_value=0, upscale_interpolation=cv2.INTER_LINEAR, downscale_interpolation=cv2.INTER_AREA, return_pad_info=False):
    h, w = img.shape[:2]
    pad_size = (w, h)
    pad_pos = (0, 0)
    if h != w:
        sz = max(h, w)
        px1 = (sz - w) // 2
        py1 = (sz - h) // 2
        shape = (sz, sz) if img.ndim == 2 else (sz, sz, img.shape[-1])
        padded = np.full(shape, pad_value, dtype=img.dtype)
        padded[py1: py1 + h, px1: px1 + w] = img
        h, w = padded.shape[:2]
        img = padded
        pad_size = (w, h)
        pad_pos = (px1, py1)
    if h != target_size or w != target_size:
        img = smart_resize(img, (target_size, target_size), upscale_interpolation=upscale_interpolation, downscale_interpolation=downscale_interpolation)
    if return_pad_info:
        return img, pad_size, pad_pos
    return img


def img_alpha_blending(
    drawables: List[np.ndarray],
    xyxy=None,
    output_type='numpy',
    final_size=None,
    max_depth_val=255,
    premultiplied=True,
):
    if isinstance(drawables, (np.ndarray, dict)):
        drawables = [drawables]

    if xyxy is not None:
        final_size = [xyxy[3] - xyxy[1], xyxy[2] - xyxy[0]]
        x1, y1, x2, y2 = xyxy
    elif final_size is None:
        d = drawables[0]
        if isinstance(d, dict):
            d = d['img']
        final_size = d.shape[:2]

    final_rgb = np.zeros((final_size[0], final_size[1], 3), dtype=np.float32)
    final_alpha = np.zeros_like(final_rgb[..., [0]])
    final_depth = None

    for drawable_img in drawables:
        dxyxy = None
        depth = None
        if isinstance(drawable_img, dict):
            depth = drawable_img.get('depth', None)
            tag = drawable_img.get('tag', None)
            if depth is not None:
                if depth.ndim == 2:
                    depth = depth[..., None]
                if final_depth is None:
                    final_depth = np.full_like(final_alpha, fill_value=max_depth_val)
            if 'xyxy' in drawable_img:
                dxyxy = drawable_img['xyxy']
                dx1, dy1, dx2, dy2 = dxyxy
            drawable_img = drawable_img['img']
            if dxyxy is not None:
                if dx1 < 0:
                    drawable_img = drawable_img[:, -dx1:]
                    if depth is not None:
                        depth = depth[:, -dx1:]
                    dx1 = 0
                if dy1 < 0:
                    drawable_img = drawable_img[-dy1:]
                    if depth is not None:
                        depth = depth[-dy1:]
                    dy1 = 0

        if drawable_img.ndim == 3 and drawable_img.shape[-1] == 3:
            drawable_alpha = np.ones_like(drawable_img[..., [-1]])
        else:
            drawable_alpha = drawable_img[..., [-1]] / 255

        drawable_img = drawable_img[..., :3]

        if xyxy is not None:
            if dxyxy is None:
                drawable_img = drawable_img[y1: y2, x1: x2]
            else:
                intersection = bbox_intersection(xyxy, dxyxy)
                if intersection is None:
                    continue
                ix1, iy1, ix2, iy2 = intersection
                if depth is not None:
                    depth = depth[iy1-dy1: iy2-dy1, ix1-dx1: ix2-dx1]
                    drawable_alpha = drawable_alpha[iy1-dy1: iy2-dy1, ix1-dx1: ix2-dx1]
                    update_mask = (final_depth[iy1-y1: iy2-y1, ix1-x1: ix2-x1] > depth).astype(np.uint8)
                    final_depth[iy1-y1: iy2-y1, ix1-x1: ix2-x1] = update_mask * depth + (1-update_mask) * final_depth[iy1-y1: iy2-y1, ix1-x1: ix2-x1]
                    drawable_img = drawable_img[iy1-dy1: iy2-dy1, ix1-dx1: ix2-dx1]
                    final_rgb[iy1-y1: iy2-y1, ix1-x1: ix2-x1] = update_mask * (final_rgb[iy1-y1: iy2-y1, ix1-x1: ix2-x1] * (1-drawable_alpha) + drawable_img) + \
                        (1 - update_mask) * (drawable_img * (1-final_alpha[iy1-y1: iy2-y1, ix1-x1: ix2-x1]) + final_rgb[iy1-y1: iy2-y1, ix1-x1: ix2-x1])
                    final_alpha[iy1-y1: iy2-y1, ix1-x1: ix2-x1] = np.clip(final_alpha[iy1-y1: iy2-y1, ix1-x1: ix2-x1] + drawable_alpha, 0, 1)
                else:
                    drawable_alpha = drawable_alpha[iy1-dy1: iy2-dy1, ix1-dx1: ix2-dx1]
                    final_alpha[iy1-y1: iy2-y1, ix1-x1: ix2-x1] += drawable_alpha
                    drawable_img = drawable_img[iy1-dy1: iy2-dy1, ix1-dx1: ix2-dx1]
                    final_rgb[iy1-y1: iy2-y1, ix1-x1: ix2-x1] = final_rgb[iy1-y1: iy2-y1, ix1-x1: ix2-x1] * (1-drawable_alpha) + drawable_img
                    continue

        elif dxyxy is None:
            if depth is not None:
                update_mask = (final_depth > depth).astype(np.uint8)
                final_depth = update_mask * depth + (1-update_mask) * final_depth
                final_rgb = update_mask * (final_rgb * (1-drawable_alpha) + drawable_img) + \
                    (1 - update_mask) * (drawable_img * (1-final_alpha) + final_rgb)
                final_alpha = np.clip(final_alpha + drawable_alpha, 0, 1)
            else:
                final_alpha += drawable_alpha
                final_alpha = np.clip(final_alpha, 0, 1)
                if not premultiplied:
                    drawable_img = drawable_img * drawable_alpha
                final_rgb = final_rgb * (1 - drawable_alpha) + drawable_img
        else:
            if depth is not None:
                update_mask = (final_depth[dy1: dy2, dx1: dx2] > depth).astype(np.uint8)
                update_mask = update_mask * (drawable_alpha > 0.1)
                final_depth[dy1: dy2, dx1: dx2] = update_mask * depth + (1-update_mask) * final_depth[dy1: dy2, dx1: dx2]
                final_rgb[dy1: dy2, dx1: dx2] = update_mask * (final_rgb[dy1: dy2, dx1: dx2] * (1-drawable_alpha) + drawable_img) + \
                    (1 - update_mask) * (drawable_img * (1-final_alpha[dy1: dy2, dx1: dx2]) + final_rgb[dy1: dy2, dx1: dx2])
                final_alpha[dy1: dy2, dx1: dx2] = np.clip(final_alpha[dy1: dy2, dx1: dx2] + drawable_alpha, 0, 1)
            else:
                final_alpha[dy1: dy2, dx1: dx2] += drawable_alpha
                final_alpha = np.clip(final_alpha, 0, 1)
                if not premultiplied:
                    drawable_img = drawable_img * drawable_alpha
                final_rgb[dy1: dy2, dx1: dx2] = final_rgb[dy1: dy2, dx1: dx2] * (1-drawable_alpha) + drawable_img

    final_alpha = np.clip(final_alpha, 0, 1) * 255
    final = np.concatenate([final_rgb, final_alpha], axis=2)
    final = np.clip(final, 0, 255).astype(np.uint8)

    output_type = output_type.lower()
    if output_type == 'pil':
        final = Image.fromarray(final)
    elif output_type == 'dict':
        final = {'img': final}
        if final_depth is not None:
            final['depth'] = final_depth

    return final


def build_alpha_pyramid(color, alpha, dk=1.2):
    # Written by lvmin at Stanford
    # Massive iterative Gaussian filters are mathematically consistent to pyramid.
    pyramid = []
    current_premultiplied_color = color * alpha
    current_alpha = alpha

    while True:
        pyramid.append((current_premultiplied_color, current_alpha))

        H, W, C = current_alpha.shape
        if min(H, W) == 1:
            break

        current_premultiplied_color = cv2.resize(current_premultiplied_color, (int(W / dk), int(H / dk)), interpolation=cv2.INTER_AREA)
        current_alpha = cv2.resize(current_alpha, (int(W / dk), int(H / dk)), interpolation=cv2.INTER_AREA)[:, :, None]
    return pyramid[::-1]


def pad_rgb(np_rgba_hwc_uint8, return_format='rgb', to_uint8=False, keep_ori_pixel=True):
    # Written by lvmin at Stanford
    np_rgba_hwc = np_rgba_hwc_uint8.astype(np.float32) / 255.0

    if keep_ori_pixel:
        ori_rgb = np_rgba_hwc[..., :3].copy()
        ori_alpha = np_rgba_hwc[..., [-1]].copy()

    pyramid = build_alpha_pyramid(color=np_rgba_hwc[..., :3], alpha=np_rgba_hwc[..., 3:])

    top_c, top_a = pyramid[0]
    fg = np.sum(top_c, axis=(0, 1), keepdims=True) / np.sum(top_a, axis=(0, 1), keepdims=True).clip(1e-8, 1e32)

    for layer_c, layer_a in pyramid:
        layer_h, layer_w, _ = layer_c.shape
        fg = cv2.resize(fg, (layer_w, layer_h), interpolation=cv2.INTER_LINEAR)
        fg = layer_c + fg * (1.0 - layer_a)

    if keep_ori_pixel:
        fg = np.clip(ori_alpha * ori_rgb + (1-ori_alpha) * fg, 0, 1)

    if return_format == 'argb':
        fg = np.concatenate([np_rgba_hwc[..., 3:], fg], axis=2)

    if to_uint8:
        fg = (fg * 255).astype(np.uint8)

    return fg


def checkerboard(shape):
    return np.indices(shape).sum(axis=0) % 2