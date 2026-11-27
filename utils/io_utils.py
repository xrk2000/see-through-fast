'''Trimmed IO helpers for See-through inference (json / psd / image list).'''
import os
import os.path as osp
from pathlib import Path
import json
import gzip

import numpy as np
from PIL import Image

NP_BOOL_TYPES = (np.bool_,)
NP_FLOAT_TYPES = (np.float16, np.float32, np.float64)
NP_INT_TYPES = (np.int8, np.int16, np.int32, np.int64, np.intc,
                np.uint8, np.uint16, np.uint32, np.uint64, np.uint)


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.ScalarType):
            if isinstance(obj, NP_BOOL_TYPES):
                return bool(obj)
            elif isinstance(obj, NP_FLOAT_TYPES):
                return float(obj)
            elif isinstance(obj, NP_INT_TYPES):
                return int(obj)
        return json.JSONEncoder.default(self, obj)


def serialize_np(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.ScalarType):
        if isinstance(obj, NP_BOOL_TYPES):
            return bool(obj)
        elif isinstance(obj, NP_FLOAT_TYPES):
            return float(obj)
        elif isinstance(obj, NP_INT_TYPES):
            return int(obj)
    return obj


def json_dump_nested_obj(obj, **kwargs):
    def _default(obj):
        if isinstance(obj, (np.ndarray, np.ScalarType)):
            return serialize_np(obj)
        return obj.__dict__
    return json.dumps(obj, default=lambda o: _default(o), ensure_ascii=False, **kwargs)


def json2dict(json_path: str):
    if json_path.lower().endswith('.gz'):
        with gzip.open(json_path, 'rt', encoding='utf8') as f:
            return json.load(f)
    with open(json_path, 'r', encoding='utf8') as f:
        return json.loads(f.read())


def dict2json(adict: dict, json_path: str, compress=None):
    if compress is None:
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(adict, ensure_ascii=False, cls=NumpyEncoder))
    elif compress == 'gzip':
        if not json_path.endswith('.gz'):
            json_path += '.gz'
        with gzip.open(json_path, 'wt', encoding="utf8") as zipfile:
            json.dump(adict, zipfile, ensure_ascii=False, cls=NumpyEncoder)
    else:
        raise Exception(f'Invalid compression: {compress}')


IMG_EXT = ['.bmp', '.jpg', '.png', '.jpeg', '.webp', '.jxl']


def find_all_imgs(img_dir, abs_path=False, sort=False):
    imglist = []
    for filename in os.listdir(img_dir):
        if filename.startswith('.'):
            continue
        if Path(filename).suffix.lower() not in IMG_EXT:
            continue
        if abs_path:
            imglist.append(osp.join(img_dir, filename))
        else:
            imglist.append(filename)
    if sort:
        imglist.sort()
    return imglist


def save_psd(savep, img_list, h, w, pad_to_canvas=False, mode='RGBA', img_key='img'):
    """Export an (h, w) canvas; PSDImage expects size in (width, height) order."""
    from psd_tools import PSDImage
    psd_image = PSDImage.new(mode=mode, size=(w, h), depth=8)
    for imgd in img_list:
        img = imgd[img_key]
        x1 = y1 = 0
        if 'xyxy' in imgd:
            x1, y1, x2, y2 = imgd['xyxy']
        if 'xyxy' in imgd and pad_to_canvas:
            img_padded = np.zeros((h, w, 4), dtype=np.uint8)
            img_padded[y1: y2, x1: x2] = img
            x1 = y1 = 0
            img = img_padded
        img = Image.fromarray(img)
        layer_name = 'undefined'
        if 'layer_name' in imgd:
            layer_name = imgd['layer_name']
        elif 'tag' in imgd:
            layer_name = imgd['tag']
        psd_image.create_pixel_layer(img, name=layer_name, top=y1, left=x1, opacity=255)
    psd_image.save(savep)