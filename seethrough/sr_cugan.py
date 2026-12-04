"""Real-CUGAN(保守档 4x)可选超分:加载、分块推理、alpha 感知逐层放大。

架构改编自 chaiNNer spandrel(MIT License, (c) chaiNNer team)
`spandrel/architectures/RealCUGAN/__arch/upcunet_v3.py`(上游模型 © bilibili aiLAB)。
权重无开源许可、不分发:见 sr_weights.py 的下载链与许可说明。

导出路径上的用法(backend.execute):透明区 RGB 先做 alpha-bleed 延展(只影响 SR
边缘引导,输出仍由原 alpha 遮罩),RGB 送 UpCunet4x 分块推理得 4x,再缩放到目标
画布;alpha 单独用 LANCZOS4/AREA 缩放,避免颜色污染透明边缘。
"""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from utils.cv import smart_resize

logger = None  # set by callers if needed; keep module import side-effect free


# --------------------------------------------------------------- 架构(vendored, MIT)
# 与 spandrel upcunet_v3.py 逐行一致(仅保留 4x 所需类,去掉 cache 工具与装饰器)。
class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=8, bias=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels // reduction, 1, 1, 0, bias=bias)
        self.conv2 = nn.Conv2d(in_channels // reduction, in_channels, 1, 1, 0, bias=bias)

    def forward(self, x):
        if 'Half' in x.type():
            x0 = torch.mean(x.float(), dim=(2, 3), keepdim=True).half()
        else:
            x0 = torch.mean(x, dim=(2, 3), keepdim=True)
        x0 = self.conv1(x0)
        x0 = F.relu(x0, inplace=True)
        x0 = self.conv2(x0)
        x0 = torch.sigmoid(x0)
        return torch.mul(x, x0)


class UNetConv(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, se):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(mid_channels, out_channels, 3, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.seblock = SEBlock(out_channels, reduction=8, bias=True) if se else None

    def forward(self, x):
        z = self.conv(x)
        if self.seblock is not None:
            z = self.seblock(z)
        return z


class UNet1(nn.Module):
    def __init__(self, in_channels, out_channels, deconv):
        super().__init__()
        self.conv1 = UNetConv(in_channels, 32, 64, se=False)
        self.conv1_down = nn.Conv2d(64, 64, 2, 2, 0)
        self.conv2 = UNetConv(64, 128, 64, se=True)
        self.conv2_up = nn.ConvTranspose2d(64, 64, 2, 2, 0)
        self.conv3 = nn.Conv2d(64, 64, 3, 1, 0)
        self.conv_bottom = nn.ConvTranspose2d(64, out_channels, 4, 2, 3) if deconv \
            else nn.Conv2d(64, out_channels, 3, 1, 0)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv1_down(x1)
        x1 = F.pad(x1, (-4, -4, -4, -4))
        x2 = F.leaky_relu(x2, 0.1, inplace=True)
        x2 = self.conv2(x2)
        x2 = self.conv2_up(x2)
        x2 = F.leaky_relu(x2, 0.1, inplace=True)
        x3 = self.conv3(x1 + x2)
        x3 = F.leaky_relu(x3, 0.1, inplace=True)
        return self.conv_bottom(x3)


class UNet2(nn.Module):
    def __init__(self, in_channels, out_channels, deconv):
        super().__init__()
        self.conv1 = UNetConv(in_channels, 32, 64, se=False)
        self.conv1_down = nn.Conv2d(64, 64, 2, 2, 0)
        self.conv2 = UNetConv(64, 64, 128, se=True)
        self.conv2_down = nn.Conv2d(128, 128, 2, 2, 0)
        self.conv3 = UNetConv(128, 256, 128, se=True)
        self.conv3_up = nn.ConvTranspose2d(128, 128, 2, 2, 0)
        self.conv4 = UNetConv(128, 64, 64, se=True)
        self.conv4_up = nn.ConvTranspose2d(64, 64, 2, 2, 0)
        self.conv5 = nn.Conv2d(64, 64, 3, 1, 0)
        self.conv_bottom = nn.ConvTranspose2d(64, out_channels, 4, 2, 3) if deconv \
            else nn.Conv2d(64, out_channels, 3, 1, 0)

    def forward(self, x, alpha: float = 1):
        x1 = self.conv1(x)
        x2 = self.conv1_down(x1)
        x1 = F.pad(x1, (-16, -16, -16, -16))
        x2 = F.leaky_relu(x2, 0.1, inplace=True)
        x2 = self.conv2(x2)
        x3 = self.conv2_down(x2)
        x2 = F.pad(x2, (-4, -4, -4, -4))
        x3 = F.leaky_relu(x3, 0.1, inplace=True)
        x3 = self.conv3(x3)
        x3 = self.conv3_up(x3)
        x3 = F.leaky_relu(x3, 0.1, inplace=True)
        x4 = self.conv4(x2 + x3)
        x4 *= alpha
        x4 = self.conv4_up(x4)
        x4 = F.leaky_relu(x4, 0.1, inplace=True)
        x5 = self.conv5(x1 + x4)
        x5 = F.leaky_relu(x5, 0.1, inplace=True)
        return self.conv_bottom(x5)


class UpCunet4x(nn.Module):
    def __init__(self, *, in_channels=3, out_channels=3):
        super().__init__()
        self.unet1 = UNet1(in_channels, 64, deconv=True)
        self.unet2 = UNet2(64, 64, deconv=False)
        self.ps = nn.PixelShuffle(2)
        self.conv_final = nn.Conv2d(64, 4 * out_channels, 3, 1, padding=0, bias=True)

    def forward(self, x, alpha: float = 1):
        _, _, h0, w0 = x.shape
        x00 = x
        ph = ((h0 - 1) // 2 + 1) * 2
        pw = ((w0 - 1) // 2 + 1) * 2
        x = F.pad(x, (19, 19 + pw - w0, 19, 19 + ph - h0), 'reflect')
        x = self.unet1.forward(x)
        x0 = self.unet2.forward(x, alpha)
        x1 = F.pad(x, (-20, -20, -20, -20))
        x = torch.add(x0, x1)
        x = self.conv_final(x)
        x = F.pad(x, (-1, -1, -1, -1))
        x = self.ps(x)
        if w0 != pw or h0 != ph:
            x = x[:, :, :h0 * 4, :w0 * 4]
        x += F.interpolate(x00, scale_factor=4, mode='nearest')
        return x


# --------------------------------------------------------------- 加载
def load_cugan(path, device=None):
    sd = torch.load(str(path), map_location='cpu', weights_only=True)
    if isinstance(sd, dict):
        sd = sd.get('state_dict', sd)
        sd = {(k[len('model.'):] if k.startswith('model.') else k): v for k, v in sd.items()}
    model = UpCunet4x(in_channels=3, out_channels=3)
    model.load_state_dict(sd, strict=True)
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    if str(device).startswith('cuda'):
        model = model.half()
    model.eval()
    return model


# --------------------------------------------------------------- 分块推理
def _side_weights(n, ov, lo_clamped, hi_clamped):
    w = np.ones(n, np.float32)
    if not lo_clamped:
        w[:ov] = np.linspace(1.0 / ov, 1, ov)
    if not hi_clamped:
        w[-ov:] = np.linspace(1, 1.0 / ov, ov)
    return w


def tiled_upscale(model, x01, tile=512, overlap=32):
    '''float32 0..1 HxWx3 -> 4x HxWx3,重叠 tile 线性混合防接缝。'''
    h, w = x01.shape[:2]
    out = np.zeros((h * 4, w * 4, 3), np.float32)
    wsum = np.zeros((h * 4, w * 4, 1), np.float32)
    dev = next(model.parameters()).device
    half = next(model.parameters()).dtype == torch.float16
    stride = max(1, tile - 2 * overlap)
    ov = min(overlap, tile // 2)
    for y0 in range(0, h, stride):
        ya, yb = max(0, y0 - ov), min(h, y0 + tile + ov)
        yb = max(yb, min(h, y0 + tile))
        wy = np.repeat(_side_weights(yb - ya, ov, ya == 0, yb == h), 4)
        for x0 in range(0, w, stride):
            xa, xb = max(0, x0 - ov), min(w, x0 + tile + ov)
            xb = max(xb, min(w, x0 + tile))
            wx = np.repeat(_side_weights(xb - xa, ov, xa == 0, xb == w), 4)
            inp = torch.from_numpy(np.ascontiguousarray(x01[ya:yb, xa:xb].transpose(2, 0, 1)))[None]
            inp = inp.to(dev)
            if half:
                inp = inp.half()
            with torch.no_grad():
                o = model(inp)[0].float().clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
            w2 = (wy[:, None] * wx[None, :])[..., None]
            out[4 * ya:4 * yb, 4 * xa:4 * xb] += o * w2
            wsum[4 * ya:4 * yb, 4 * xa:4 * xb] += w2
    return out / np.maximum(wsum, 1e-6)


# --------------------------------------------------------------- alpha 感知放大
def extend_rgb_under_alpha(rgb01, a01, sigma=8.0):
    '''透明区 RGB 用归一化高斯模糊(alpha bleed)延展,给 SR 提供边缘颜色引导。'''
    if a01.min() > 0.03:
        return rgb01
    af = a01[..., None]
    num = cv2.GaussianBlur(rgb01 * af, (0, 0), sigma)
    den = cv2.GaussianBlur(a01, (0, 0), sigma)[..., None]
    ext = num / np.maximum(den, 1e-6)
    return np.where(af > 0.03, rgb01, ext)


def upscale_rgba_layers(layers, fullpage, target, model, tile=512, overlap=32):
    '''逐层 RGBA:RGB 走 Real-CUGAN,alpha 单独 LANCZOS4/AREA,坐标按 bbox 贴回。'''
    src_h, src_w = fullpage.shape[:2]
    tx, ty = target / float(src_w), target / float(src_h)

    def process(img):
        h, w = img.shape[:2]
        a = img[..., 3].astype(np.float32) / 255.0
        a_t = smart_resize(a, (target, target),
                           upscale_interpolation=cv2.INTER_LANCZOS4,
                           downscale_interpolation=cv2.INTER_AREA)
        out_rgb = np.zeros((target, target, 3), np.float32)
        if a.max() > 0.03:
            mask = (a > 0.03).astype(np.uint8)
            ys, xs = np.where(mask > 0)
            m = 8
            y0, y1 = max(0, ys.min() - m), min(h, ys.max() + 1 + m)
            x0, x1 = max(0, xs.min() - m), min(w, xs.max() + 1 + m)
            rgb = img[y0:y1, x0:x1, :3].astype(np.float32) / 255.0
            ext = extend_rgb_under_alpha(rgb, a[y0:y1, x0:x1])
            sr = tiled_upscale(model, ext, tile=tile, overlap=overlap)
            tw = max(1, int(round((x1 - x0) * tx)))
            th = max(1, int(round((y1 - y0) * ty)))
            interp = cv2.INTER_AREA if sr.shape[0] >= th and sr.shape[1] >= tw else cv2.INTER_LANCZOS4
            rgb_t = cv2.resize(sr, (tw, th), interpolation=interp)
            dx0, dy0 = int(round(x0 * tx)), int(round(y0 * ty))
            dx1, dy1 = min(target, dx0 + tw), min(target, dy0 + th)
            out_rgb[dy0:dy1, dx0:dx1] = rgb_t[:dy1 - dy0, :dx1 - dx0]
        out = np.concatenate([np.clip(out_rgb, 0, 1), a_t[..., None]], axis=2)
        return (out * 255.0).clip(0, 255).astype(np.uint8)

    return {tag: process(img) for tag, img in layers.items()}, process(fullpage)