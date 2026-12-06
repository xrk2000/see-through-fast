'''Real-CUGAN 可选超分模块的纯 CPU 测试(假模型,不加载真实权重)。'''
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from seethrough import sr_cugan as sr


class FakeModel(nn.Module):
    '''最近邻 4x,逐像素操作,分块与整图结果必须一致。'''

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return F.interpolate(x, scale_factor=4, mode='nearest')


class ExplodingModel(nn.Module):
    '''被调用即失败:验证小部件回退路径不经过模型推理。'''

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        raise AssertionError('小部件不应进入模型推理')


def test_extend_rgb_under_alpha_keeps_opaque_and_bleeds_transparent():
    rgb = np.zeros((8, 8, 3), np.float32)
    rgb[:, :4, 0] = 1.0  # 左半不透明,红色
    a = np.zeros((8, 8), np.float32)
    a[:, :4] = 1.0
    ext = sr.extend_rgb_under_alpha(rgb, a)
    assert np.allclose(ext[:, :4], rgb[:, :4])          # 不透明区原样保留
    right = ext[:, 4:]
    assert right[..., 0].max() > 0.5                     # 透明区被红色延展
    assert np.allclose(right[..., 1], 0, atol=1e-6)


def test_extend_rgb_under_alpha_fully_opaque_is_noop():
    rgb = np.random.default_rng(0).random((6, 6, 3)).astype(np.float32)
    a = np.ones((6, 6), np.float32)
    assert np.allclose(sr.extend_rgb_under_alpha(rgb, a), rgb)


def test_tiled_upscale_matches_whole_image():
    rng = np.random.default_rng(1)
    x = rng.random((37, 53, 3)).astype(np.float32)
    model = FakeModel()
    tiled = sr.tiled_upscale(model, x, tile=16, overlap=4)
    whole = F.interpolate(torch.from_numpy(x).permute(2, 0, 1)[None],
                          scale_factor=4, mode='nearest')[0].permute(1, 2, 0).numpy()
    assert tiled.shape == (x.shape[0] * 4, x.shape[1] * 4, 3)
    assert np.allclose(tiled, whole, atol=1e-5)


def test_reflect_padding_threshold_20px():
    '''reflect padding 固定 19px,torch 要求 padding < 输入维度:
    20×20 是真实架构可运行的最小边长,11×20 直接报错(小部件回退的由来)'''
    import torch as _t
    model = sr.UpCunet4x(in_channels=3, out_channels=3)
    with _t.no_grad():
        assert model(_t.rand(1, 3, 20, 20)).shape == (1, 3, 80, 80)
        with pytest.raises(RuntimeError, match='Padding size should be less'):
            model(_t.rand(1, 3, 11, 20))


def test_tiny_part_falls_back_to_lanczos():
    '''<20px 部件不走模型(否则 reflect padding 崩溃),回退 Lanczos4 4x'''
    import cv2
    x = np.random.default_rng(4).random((11, 20, 3)).astype(np.float32)
    out = sr.tiled_upscale(ExplodingModel(), x)
    assert out.shape == (44, 80, 3)
    assert np.allclose(out, cv2.resize(x, (80, 44), interpolation=cv2.INTER_LANCZOS4),
                       atol=1e-6)


def test_upscale_rgba_layers_shapes_alpha_and_transparency():
    import cv2
    rng = np.random.default_rng(2)
    h = w = 64
    img = np.zeros((h, w, 4), np.uint8)
    img[16:48, 16:48, :3] = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
    img[16:48, 16:48, 3] = 255
    empty = np.zeros((h, w, 4), np.uint8)
    layers = {'face': img, 'tail': empty}
    target = 256
    out, full = sr.upscale_rgba_layers(layers, img, target, FakeModel())
    assert out['face'].shape == (target, target, 4) and out['face'].dtype == np.uint8
    assert full.shape == (target, target, 4)
    # alpha 单独缩放:与 LANCZOS4 直接放大一致
    a_src = img[..., 3].astype(np.float32) / 255
    # LANCZOS 振铃可能越界; 输出 alpha 会 clip 到 [0,1],期望值同样 clip
    a_expect = np.clip(cv2.resize(a_src, (target, target), interpolation=cv2.INTER_LANCZOS4), 0, 1)
    assert np.allclose(out['face'][..., 3].astype(np.float32) / 255, a_expect, atol=0.01)
    # 全透明部件保持全透明
    assert out['tail'][..., 3].max() == 0
    # bbox(含 8px margin)外无颜色
    assert out['face'][:24, :24, :3].max() == 0


def test_load_cugan_roundtrip_state_dict(tmp_path):
    model = sr.UpCunet4x(in_channels=3, out_channels=3)
    path = tmp_path / 'sd.pth'
    torch.save(model.state_dict(), path)
    loaded = sr.load_cugan(path, device='cpu')
    for (k1, p1), (k2, p2) in zip(model.state_dict().items(), loaded.state_dict().items()):
        assert k1 == k2
        assert torch.equal(p1, p2)
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        assert loaded(x).shape == (1, 3, 256, 256)


def test_load_cugan_strips_model_prefix_and_wrapper(tmp_path):
    model = sr.UpCunet4x(in_channels=3, out_channels=3)
    sd = {f'model.{k}': v for k, v in model.state_dict().items()}
    path = tmp_path / 'wrapped.pth'
    torch.save({'state_dict': sd}, path)
    loaded = sr.load_cugan(path, device='cpu')
    assert torch.equal(next(loaded.parameters()), next(model.parameters()))


@pytest.mark.parametrize('target', [128, 256])
def test_upscale_rgba_layers_target_sizes(target):
    rng = np.random.default_rng(3)
    img = np.zeros((64, 64, 4), np.uint8)
    img[..., :3] = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    img[..., 3] = 255
    out, _ = sr.upscale_rgba_layers({'x': img}, img, target, FakeModel())
    assert out['x'].shape == (target, target, 4)