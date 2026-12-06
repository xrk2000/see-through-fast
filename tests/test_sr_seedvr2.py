'''SeedVR2-3B 超分:权重链/可用性矩阵/下载回退与推理契约(不触真实权重与 GPU)。'''
import hashlib
import io
import urllib.error

import numpy as np
import pytest

from seethrough import sr_weights as sw


def _shrink_files(monkeypatch):
    '''把三个权重的记录大小缩到假数据尺寸,便于在 tmp 目录伪造。'''
    dit8 = sw.SEEDVR2_DIT_FILES['fp8']
    dit16 = sw.SEEDVR2_DIT_FILES['fp16']
    monkeypatch.setitem(sw.SEEDVR2_DIT_FILES, 'fp8', (dit8[0], 4, hashlib.sha256(b'dit8').hexdigest()))
    monkeypatch.setitem(sw.SEEDVR2_DIT_FILES, 'fp16', (dit16[0], 5, hashlib.sha256(b'dit16').hexdigest()))
    monkeypatch.setattr(sw, 'SEEDVR2_VAE', (sw.SEEDVR2_VAE[0], 7, hashlib.sha256(b'vaedata').hexdigest()))


def test_seedvr2_urls_default_chain_and_env_override(monkeypatch):
    monkeypatch.delenv(sw.SEEDVR2_URL_ENV, raising=False)
    urls = sw.seedvr2_urls('diffusion_models/x.safetensors')
    assert urls[0].startswith('https://modelscope.cn/api/v1/models/Comfy-Org/SeedVR2/repo')
    assert urls[1] == 'https://hf-mirror.com/Comfy-Org/SeedVR2/resolve/main/diffusion_models/x.safetensors'
    assert urls[2] == 'https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/x.safetensors'
    monkeypatch.setenv(sw.SEEDVR2_URL_ENV, 'https://mirror.example/SeedVR2/main/')
    assert sw.seedvr2_urls('vae/y.safetensors') == ['https://mirror.example/SeedVR2/main/vae/y.safetensors']


def test_seedvr2_availability_matrix_and_dit_precedence(tmp_path, monkeypatch):
    _shrink_files(monkeypatch)
    root = tmp_path / 'seedvr2'
    root.mkdir()
    assert sw.seedvr2_available(str(tmp_path)) is False
    assert sw.seedvr2_dit_path(str(tmp_path)) is None
    # 仅 fp8
    (root / 'seedvr2_3b_fp8_e4m3fn.safetensors').write_bytes(b'dit8')
    assert sw.seedvr2_available(str(tmp_path)) is False, '缺 VAE 仍不可用'
    (root / sw.SEEDVR2_VAE[0].split('/')[-1]).write_bytes(b'vaedata')
    assert sw.seedvr2_available(str(tmp_path)) is True
    assert sw.seedvr2_dit_path(str(tmp_path)).name == 'seedvr2_3b_fp8_e4m3fn.safetensors'
    # fp16 并存时 fp8 优先;删 fp8 后回退 fp16
    (root / 'seedvr2_3b_fp16.safetensors').write_bytes(b'dit16')
    assert sw.seedvr2_dit_path(str(tmp_path)).name == 'seedvr2_3b_fp8_e4m3fn.safetensors'
    (root / 'seedvr2_3b_fp8_e4m3fn.safetensors').unlink()
    assert sw.seedvr2_available(str(tmp_path)) is True
    assert sw.seedvr2_dit_path(str(tmp_path)).name == 'seedvr2_3b_fp16.safetensors'


def test_valid_seedvr2_file_checks_sha_and_size(tmp_path, monkeypatch):
    _shrink_files(monkeypatch)
    p = tmp_path / 'seedvr2_3b_fp8_e4m3fn.safetensors'
    p.write_bytes(b'dit8')
    assert sw.valid_seedvr2_file(p) is True
    p.write_bytes(b'dit9')  # 同尺寸错误内容
    assert sw.valid_seedvr2_file(p) is False
    assert sw.valid_seedvr2_file(tmp_path / 'unknown.safetensors') is False
    assert sw.valid_seedvr2_file(tmp_path / 'missing.safetensors') is False


def test_seedvr2_download_chain_falls_back_with_verification(tmp_path, monkeypatch):
    _shrink_files(monkeypatch)
    monkeypatch.delenv(sw.SEEDVR2_URL_ENV, raising=False)
    calls = []
    payloads = {'diffusion_models': b'dit8', 'vae': b'vaedata'}

    def open_url(url, *, timeout, context):
        calls.append(url)
        if 'modelscope.cn' in url:
            raise urllib.error.URLError('mirror down')
        rel = url.split('/resolve/main/')[-1]
        response = io.BytesIO(payloads[rel.split('/')[0]])
        response.headers = {'Content-Length': str(len(payloads[rel.split('/')[0]]))}
        return response

    monkeypatch.setattr(sw.urllib.request, 'urlopen', open_url)
    sw.download_seedvr2(str(tmp_path), 'fp8')
    assert calls == [
        'https://modelscope.cn/api/v1/models/Comfy-Org/SeedVR2/repo?Revision=master&FilePath=diffusion_models/seedvr2_3b_fp8_e4m3fn.safetensors',
        'https://hf-mirror.com/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_fp8_e4m3fn.safetensors',
        'https://modelscope.cn/api/v1/models/Comfy-Org/SeedVR2/repo?Revision=master&FilePath=vae/ema_vae_fp16.safetensors',
        'https://hf-mirror.com/Comfy-Org/SeedVR2/resolve/main/vae/ema_vae_fp16.safetensors',
    ]
    assert (tmp_path / 'seedvr2' / 'seedvr2_3b_fp8_e4m3fn.safetensors').read_bytes() == b'dit8'
    assert (tmp_path / 'seedvr2' / 'ema_vae_fp16.safetensors').read_bytes() == b'vaedata'
    assert not list((tmp_path / 'seedvr2').glob('*.part')), '.part 临时文件应清理'


def test_seedvr2_bbox_tiles_regions_over_cap(monkeypatch):
    try:
        from seethrough.vendor.seedvr2.src.core import generation as gen
    except ImportError as exc:
        pytest.skip(f'vendored deps unavailable: {exc}')
    import torch
    from seethrough import sr_seedvr2 as s2
    from types import SimpleNamespace

    calls = []

    def fake_loop(runner, images, **kw):
        calls.append(tuple(images.shape))
        return torch.zeros((1, images.shape[1], images.shape[2], 3), dtype=torch.float16)

    monkeypatch.setattr(gen, 'generation_loop', fake_loop)
    runner = SimpleNamespace(debug=None, dit=SimpleNamespace(to=lambda device: None))
    ext = np.linspace(0, 1, 900 * 900 * 3, dtype=np.float32).reshape(900, 900, 3)
    out = s2.seedvr2_bbox(runner, ext, (2000, 2000))
    assert len(calls) == 4, '2000² 超上限 -> 1536+128 重叠分块 2x2'
    for shape in calls:
        assert shape[1] <= s2.SEEDVR2_TILE[0] + 2 * s2.SEEDVR2_TILE_OVERLAP
        assert shape[2] <= s2.SEEDVR2_TILE[1] + 2 * s2.SEEDVR2_TILE_OVERLAP
    assert out.shape == (2000, 2000, 3) and np.isfinite(out).all()


def test_load_seedvr2_missing_weights_guides_download(tmp_path):
    from seethrough import sr_seedvr2 as s2
    with pytest.raises(FileNotFoundError, match='download_models'):
        s2.load_seedvr2(str(tmp_path))


def test_assert_sr_deps_reports_missing_with_action_guidance(monkeypatch):
    '''增量依赖缺失时报 RuntimeError,信息含 update_env.bat 行动指引。'''
    import importlib.util

    from seethrough import sr_seedvr2 as s2
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: None)
    with pytest.raises(RuntimeError, match='update_env\\.bat'):
        s2.assert_sr_deps()
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: object())
    s2.assert_sr_deps()  # 全存在:不抛


def test_load_seedvr2_checks_deps_before_weights(tmp_path, monkeypatch):
    '''依赖预检先于权重检查:缺依赖时报依赖错误而不是"权重未下载"。'''
    from seethrough import sr_seedvr2 as s2
    monkeypatch.setattr(s2, 'assert_sr_deps',
                        lambda: (_ for _ in ()).throw(RuntimeError('缺依赖')))
    with pytest.raises(RuntimeError, match='缺依赖'):
        s2.load_seedvr2(str(tmp_path))


def test_requirements_sr_txt_matches_preflight_names():
    '''requirements-sr.txt 与预检清单一致(防两处漂移)。'''
    from pathlib import Path

    from seethrough import sr_seedvr2 as s2
    text = Path(__file__).resolve().parents[1].joinpath('requirements-sr.txt').read_text(encoding='utf-8')
    names = {line.split('#')[0].strip().replace('-', '_') for line in text.splitlines()}
    names.discard('')
    assert names == set(s2.SR_EXTRA_DEPS)


def test_seedvr2_bbox_rounds_to_16_and_calls_generation_loop(monkeypatch):
    try:
        from seethrough.vendor.seedvr2.src.core import generation as gen
    except ImportError as exc:  # 依赖不全的环境跳过推理契约
        pytest.skip(f'vendored deps unavailable: {exc}')
    import torch
    from seethrough import sr_seedvr2 as s2

    seen = {}

    def fake_loop(runner, images, **kw):
        seen['shape'] = tuple(images.shape)
        seen['dtype'] = images.dtype
        seen.update(kw)
        return torch.zeros((1, images.shape[1], images.shape[2], 3), dtype=torch.float16)

    monkeypatch.setattr(gen, 'generation_loop', fake_loop)
    ext = np.linspace(0, 1, 100 * 250 * 3, dtype=np.float32).reshape(100, 250, 3)
    from types import SimpleNamespace
    runner = SimpleNamespace(debug=None, dit=SimpleNamespace(to=lambda device: seen.setdefault('to', device)))
    out = s2.seedvr2_bbox(runner, ext, (301, 402))
    assert seen['to'] in ('cuda', 'cpu')
    assert seen['shape'] == (1, 288, 400, 3), '取整到 16 的倍数'
    assert seen['dtype'] == torch.float16
    assert seen['res_w'] == 288 and seen['cfg_scale'] == 1.0
    assert seen['seed'] == s2.SEEDVR2_SEED and seen['batch_size'] == 1
    assert out.shape == (301, 402, 3) and out.dtype == np.float32, '缩回精确目标尺寸'


# ---------------------------------------------------------------------------
# vendored rope T 轴按需构建补丁(dit_v2/rope.py,SEEDVR2_ROPE_TIGHT)
# ---------------------------------------------------------------------------

def _na_rope(dim=12):
    try:
        from seethrough.vendor.seedvr2.src.models.dit_v2.rope import NaMMRotaryEmbedding3d
    except ImportError as exc:
        pytest.skip(f'vendored deps unavailable: {exc}')
    return NaMMRotaryEmbedding3d(dim=dim)


def test_na_rope_axial_freqs_axis_length_invariant():
    '''lang rope 的位置向量是 arange(轴长无关):截短任一轴后,保留位置与长表
    逐位相同——T 轴按需构建补丁的数学基础(pixel/linspace 变体不满足,但
    NaMM 固定表路径只用 lang)。'''
    torch = pytest.importorskip('torch')
    rope = _na_rope()
    small = rope.get_axial_freqs(4, 6, 6)
    t_long = rope.get_axial_freqs(9, 6, 6)
    hw_long = rope.get_axial_freqs(4, 9, 9)
    assert torch.equal(small, t_long[:4]), 'T 轴截短必须逐位不变'
    assert torch.equal(small, hw_long[:, :6, :6]), 'H/W 轴截短必须逐位不变'


def test_na_rope_get_freqs_tight_equals_upstream(monkeypatch):
    '''紧凑模式(按需 T=max(l+f))与上游固定 (1024,128,128) 的输出逐位相同。'''
    torch = pytest.importorskip('torch')
    rope = _na_rope()
    vid = torch.tensor([[3, 5, 7]])
    txt = torch.tensor([[5]])
    monkeypatch.setenv('SEETHROUGH_SEEDVR2_ROPE_TIGHT', '1')
    tight = rope.get_freqs(vid, txt)
    monkeypatch.setenv('SEETHROUGH_SEEDVR2_ROPE_TIGHT', '0')
    upstream = rope.get_freqs(vid, txt)
    assert torch.equal(tight[0], upstream[0]) and torch.equal(tight[1], upstream[1])


def test_na_rope_get_freqs_requests_only_needed_t(monkeypatch):
    '''紧凑模式请求的 T 轴恰为 max(l+f)(批量取最大);开关关闭恢复上游 1024。'''
    torch = pytest.importorskip('torch')
    rope = _na_rope()
    reqs = []
    orig = rope.rope.get_axial_freqs

    def rec(*dims, **kw):
        reqs.append(dims)
        return orig(*dims, **kw)

    monkeypatch.setattr(rope.rope, 'get_axial_freqs', rec)
    vid = torch.tensor([[3, 5, 7], [2, 4, 4]])
    txt = torch.tensor([[5], [9]])
    # 只看 vid 表请求(3 个维度);txt 表恒为 (1024,)
    monkeypatch.setenv('SEETHROUGH_SEEDVR2_ROPE_TIGHT', '1')
    rope.get_freqs(vid, txt)
    vid_reqs = [d for d in reqs if len(d) == 3]
    assert vid_reqs[-1] == (11, 128, 128), 'T = max(l+f) = max(5+3, 9+2)'
    monkeypatch.setenv('SEETHROUGH_SEEDVR2_ROPE_TIGHT', '0')
    rope.get_freqs(vid, txt)
    vid_reqs = [d for d in reqs if len(d) == 3]
    assert vid_reqs[-1] == (1024, 128, 128), '开关关闭恢复上游固定全表'