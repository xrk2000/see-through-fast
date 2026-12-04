import cv2
import numpy as np
import pytest

from unittest.mock import patch

from seethrough.config import normalize_web_config
from seethrough.exporting.psd import export_resize
from utils.cv import smart_resize
from seethrough.web.reorder import MAX_CANVAS_PIXELS, canvas_size
import struct


def tiny_layer(v=255):
    img = np.zeros((4, 4, 4), np.uint8)
    img[..., :3] = v
    img[..., 3] = 200
    return img


WANT = {'upscale_interpolation': cv2.INTER_LANCZOS4, 'downscale_interpolation': cv2.INTER_AREA}


def capture_resize(monkeypatch):
    calls = []

    def fake(src, size, **kwargs):
        calls.append(kwargs)
        return np.zeros((size[1], size[0], src.shape[2]), src.dtype)

    import seethrough.exporting.psd as psd
    monkeypatch.setattr(psd, 'smart_resize', fake)
    return calls


def test_export_resize_requests_lanczos_upscale_and_area_downscale(monkeypatch):
    calls = capture_resize(monkeypatch)
    layers = {'legwear': tiny_layer()}
    out, page = export_resize(layers, tiny_layer(1), 8)   # 4 -> 8 放大
    export_resize({'d': np.zeros((8, 8, 4), np.uint8)}, np.zeros((8, 8, 4), np.uint8), 4)  # 缩小
    assert page.shape == (8, 8, 4) and out['legwear'].shape == (8, 8, 4)
    assert calls and all(k == WANT for k in calls)   # 两个方向都把算法选择交给 smart_resize


def test_smart_resize_selects_by_direction(monkeypatch):
    seen = []

    def fake_resize(src, size, interpolation=None):
        seen.append(interpolation)
        return np.zeros((size[1], size[0], src.shape[2]), src.dtype)

    with patch('utils.cv.cv2.resize', fake_resize):
        smart_resize(np.zeros((4, 4, 4), np.uint8), (8, 8), **WANT)
        smart_resize(np.zeros((8, 8, 4), np.uint8), (4, 4), **WANT)
    assert seen == [cv2.INTER_LANCZOS4, cv2.INTER_AREA]


def test_lanczos_overshoot_does_not_wrap_alpha():
    # Lanczos4 振铃让预乘 alpha 越过 [0,1](硬边缘实测下冲 -0.098);
    # 不 clip 转 uint8 会回绕:透明区出现 ~232 伪不透明、过冲区 280 回绕成小值
    page = np.zeros((8, 8, 4), np.uint8)
    page[..., 3] = np.where(np.arange(8)[None, :] >= 4, 255, 0).astype(np.uint8)
    layers, fullpage = export_resize({'p': page.copy()}, page, 64)
    for img in (layers['p'], fullpage):
        alpha = img[..., 3].astype(int)
        assert alpha[:, :24].max() <= 30      # 原全透明区:回绕会出现 232
        assert alpha[:, 40:].min() >= 180     # 原不透明区:过冲回绕会掉到 24 级
        assert alpha.min() >= 0 and alpha.max() <= 255


def test_zero_and_same_size_skip_resize(monkeypatch):
    calls = capture_resize(monkeypatch)
    page = np.zeros((6, 6, 4), np.uint8)
    for size in (0, None, 6):
        export_resize({'a': page}, page, size)
    assert calls == []


def test_normalize_web_config_allows_8192_and_rounds_down():
    form = {'export_size': '8192', 'resolution': '1280'}
    assert normalize_web_config(form)['export_size'] == 8192
    assert normalize_web_config({'export_size': '8320'})['export_size'] == 8192
    assert normalize_web_config({'export_size': '99999'})['export_size'] == 8192
    assert normalize_web_config({'export_size': '0'})['export_size'] == 0


def test_index_page_offers_large_export_options():
    import tempfile
    from seethrough.web import create_app
    app = create_app({'testing': True, 'project_root': tempfile.mkdtemp(),
                      'recommendation': {'vram_gb': 16, 'nf4': True, 'resolution': 1536, 'export_size': 2048}})
    html = app.test_client().get('/').get_data(as_text=True)
    for value in ('2048', '4096', '8192', '1024'):
        assert f'<option value="{value}"' in html
    assert '<option value="2048" selected>' in html


def psd_header(height, width):
    return (b'8BPS\x00\x01' + b'\x00' * 6 + struct.pack('>HIIHH', 4, height, width, 8, 3))


def test_reorder_accepts_8192_canvas_header(tmp_path):
    path = tmp_path / 'big.psd'
    path.write_bytes(psd_header(8192, 8192).ljust(26, b'\x00'))
    assert canvas_size(path) == (8192, 8192)
    path.write_bytes(psd_header(30001, 30001).ljust(26, b'\x00'))
    with pytest.raises(ValueError, match='画布'):
        canvas_size(path)
    assert MAX_CANVAS_PIXELS >= 8192 ** 2
