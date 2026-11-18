'''Trimmed torch helpers for See-through inference.'''
import random

import numpy as np
import torch
from einops import rearrange
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor
import torchvision.transforms.functional as tv_functional


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


_IMG2TENSOR_IMGTYPE = (Image.Image, np.ndarray)
_IMG2TENSOR_DIMORDER = ('bchw', 'chw', 'hwc')


def img2tensor(img, normalize=False, mean=0., std=255., dim_order='bchw', dtype=torch.float32, device='cpu'):
    assert isinstance(img, _IMG2TENSOR_IMGTYPE)
    assert dim_order in _IMG2TENSOR_DIMORDER

    if isinstance(img, Image.Image):
        img = pil_to_tensor(img)
        if dim_order == 'bchw':
            img = img.unsqueeze(0)
        elif dim_order == 'hwc':
            img = img.permute((1, 2, 0))
    else:
        if img.ndim == 2:
            img = img[..., None]
        else:
            assert img.ndim == 3
        if dim_order == 'bchw':
            img = rearrange(img, 'h w c -> c h w')[None, ...]
        elif dim_order == 'chw':
            img = rearrange(img, 'h w c -> c h w')
        img = torch.from_numpy(np.ascontiguousarray(img))

    img = img.to(device=device, dtype=dtype)

    if normalize:
        if dim_order == 'bchw':
            c = img.shape[1]
        elif dim_order == 'chw':
            c = img.shape[0]
        else:
            c = img.shape[2]
        mean = list(mean) if isinstance(mean, (list, tuple)) else [mean] * c
        std = list(std) if isinstance(std, (list, tuple)) else [std] * c
        img = tv_functional.normalize(img, mean=mean[:c], std=std[:c])

    return img


def tensor2img(t: torch.Tensor, output_type='numpy', denormalize=False, mean=0., std=255., from_mode: str = 'RGB', convert_mode: str = None, src_dim_order: str = 'chw', dtype=np.uint8, clip=(0, 255)):
    t = t.detach().to(device='cpu', dtype=torch.float32).squeeze().numpy()

    if t.ndim == 3:
        if src_dim_order == 'chw':
            t = rearrange(t, 'c h w -> h w c')
        c = t.shape[-1]
    else:
        assert t.ndim == 2, "t.ndim should be 2 or 3 after squeeze"
        c = 1

    if denormalize:
        _mean = mean if isinstance(mean, (int, float)) else np.array(mean).reshape((1, 1, -1))
        _std = std if isinstance(std, (int, float)) else np.array(std).reshape((1, 1, -1))
        t = (t * _std) + _mean

    if clip is not None:
        t = np.clip(t, clip[0], clip[1])
    image = t.astype(dtype)

    if output_type == 'pil':
        if len(image.shape) == 2:
            from_mode = 'L'
        image = Image.fromarray(image, mode=from_mode)
        if convert_mode is not None:
            image = image.convert(convert_mode)
    else:
        image = np.ascontiguousarray(image)
        assert output_type == 'numpy'
    return image


def zero_module(module):
    for p in module.parameters():
        p.detach().zero_()
    return module