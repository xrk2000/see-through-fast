"""部件级导出放大(sr_common.upscale_parts)的单元测试。

覆盖:坐标/深度同步缩放、SR 与 Lanczos 两条路径、透明部件短路、
画布边界裁剪、入参不可变(zparts 预览仍持有推理分辨率数组)。
"""
import numpy as np

from seethrough.sr_common import upscale_parts


def _part(h, w, alpha=255, seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 4), np.uint8)
    img[..., :3] = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    img[..., 3] = alpha
    depth = (rng.random((h, w)) * 255).astype(np.uint8)
    return {'img': img, 'depth': depth, 'xyxy': [100, 200, 100 + w, 200 + h],
            'depth_median': 0.5, 'tag': 'p'}


def test_upscale_parts_lanczos_scales_xyxy_depth_and_shapes():
    parts = {'a': _part(64, 32)}
    out = upscale_parts(parts, (1280, 1280), 4096, None)
    x1, y1, x2, y2 = out['a']['xyxy']
    assert [x1, y1, x2, y2] == [320, 640, 422, 845]  # 100..132 / 200..264, s=3.2
    assert out['a']['img'].shape == (205, 102, 4)
    assert out['a']['depth'].shape == (205, 102)
    assert out['a']['depth_median'] == 0.5 and out['a']['tag'] == 'p'
    # 入参不可变
    assert parts['a']['img'].shape == (64, 32, 4)
    assert parts['a']['xyxy'] == [100, 200, 132, 264]


def test_upscale_parts_sr_fn_uses_model_rgb_and_exact_size():
    calls = []

    def fake_sr(ext, size):
        calls.append((ext.shape[:2], size))
        th, tw = size
        # 模拟 cugan:返回 4x 尺寸,调用方负责缩回
        return np.full((th * 4, tw * 4, 3), 0.25, np.float32)

    parts = {'a': _part(64, 32)}
    out = upscale_parts(parts, (1280, 1280), 2560, fake_sr)
    assert calls == [((64, 32), (128, 64))]
    assert out['a']['img'].shape == (128, 64, 4)
    # RGB 来自 sr_fn 输出(0.25*255≈64);alpha 是 Lanczos 结果,恒 255 会有振铃 254
    assert abs(int(out['a']['img'][..., 0].mean()) - 64) <= 1
    assert out['a']['img'][..., 3].min() >= 250


def test_upscale_parts_transparent_part_skips_sr():
    calls = []

    def fake_sr(ext, size):
        calls.append(size)
        return np.zeros(size + (3,), np.float32)

    parts = {'a': _part(16, 16, alpha=0)}
    out = upscale_parts(parts, (1280, 1280), 4096, fake_sr)
    assert calls == [], '全透明部件不应调用模型'
    assert (out['a']['img'][..., 3] == 0).all()


def test_upscale_parts_clips_to_canvas_and_keeps_min_size():
    # 贴边部件:坐标缩放后越界要裁回画布内,且尺寸至少 1px
    p = _part(64, 64)
    p['xyxy'] = [1250, 1250, 1280, 1280]
    out = upscale_parts({'a': p}, (1280, 1280), 4096, None)
    x1, y1, x2, y2 = out['a']['xyxy']
    assert 0 <= x1 <= x2 <= 4096 and 0 <= y1 <= y2 <= 4096
    assert x2 - x1 >= 1 and y2 - y1 >= 1
    assert out['a']['img'].shape[:2] == (y2 - y1, x2 - x1)


def test_upscale_parts_downscale_uses_lanczos_path():
    parts = {'a': _part(64, 64)}
    out = upscale_parts(parts, (1280, 1280), 640, None)
    assert out['a']['xyxy'] == [50, 100, 82, 132]
    assert out['a']['img'].shape == (32, 32, 4)
    assert out['a']['depth'].shape == (32, 32)


def test_upscale_parts_part_without_depth_key():
    p = _part(32, 32)
    del p['depth']
    out = upscale_parts({'a': p}, (1280, 1280), 2560, None)
    assert 'depth' not in out['a']
    assert out['a']['img'].shape == (64, 64, 4)


# ---- 层内并集超分(c′)----

def _pair(adjacent=True):
    '''同一层的左右拆分部件(-r/-l):相邻(共享边)或分散(远离)。'''
    pr = _part(64, 64, seed=1)
    pr['tag'] = 'legwear-r'
    pr['xyxy'] = [100, 200, 164, 264]
    pl = _part(64, 64, seed=2)
    pl['tag'] = 'legwear-l'
    pl['xyxy'] = [164, 200, 228, 264] if adjacent else [1000, 200, 1064, 264]
    return {'legwear-r': pr, 'legwear-l': pl}


def test_grouped_adjacent_parts_share_one_sr_call(monkeypatch):
    monkeypatch.setenv('SEETHROUGH_SR_GROUP', '1')
    calls, notes = [], []

    def fake_sr(ext, size):
        calls.append((ext.shape, size))
        th, tw = size
        return np.full((th, tw, 3), 0.25, np.float32)

    parts = _pair(adjacent=True)
    out = upscale_parts(parts, (1280, 1280), 2560, fake_sr, progress_cb=notes.append)
    # 一次推理:输入为并集画布(128×64,两个部件各占一半),目标 256×128
    assert len(calls) == 1
    assert calls[0][0] == (64, 128, 3) and calls[0][1] == (128, 256)
    # 进度:组一次推进 2 件并标注层名
    assert notes == ['部件 2/2 · legwear(2件合并)']
    # 两个部件都拿到 SR 输出且几何与逐部件一致
    for t in ('legwear-r', 'legwear-l'):
        assert out[t]['img'].shape == (128, 128, 4)
        assert abs(int(out[t]['img'][..., 0].mean()) - 64) <= 1
        assert out[t]['xyxy'][2] - out[t]['xyxy'][0] == 128


def test_grouped_output_geometry_matches_per_part(monkeypatch):
    '''几何回归:并集超分输出的 xyxy/形状必须与逐部件(旧行为)完全一致。'''
    parts_a, parts_b = _pair(True), _pair(True)
    out_group = upscale_parts(parts_a, (1280, 1280), 2560,
                              lambda e, s: np.full((s[0], s[1], 3), 0.2, np.float32))
    monkeypatch.setenv('SEETHROUGH_SR_GROUP', '0')
    out_single = upscale_parts(parts_b, (1280, 1280), 2560,
                               lambda e, s: np.full((s[0], s[1], 3), 0.2, np.float32))
    for t in ('legwear-r', 'legwear-l'):
        assert out_group[t]['xyxy'] == out_single[t]['xyxy'], t
        assert out_group[t]['img'].shape == out_single[t]['img'].shape, t
        assert out_group[t]['depth'].shape == out_single[t]['depth'].shape, t


def test_scattered_layer_falls_back_to_per_part(monkeypatch):
    '''左右袖式分散:并集面积远超部件之和,回退逐部件,不浪费算力。'''
    monkeypatch.setenv('SEETHROUGH_SR_GROUP', '1')
    calls = []

    def fake_sr(ext, size):
        calls.append(ext.shape[:2])
        return np.full((size[0], size[1], 3), 0.3, np.float32)

    parts = _pair(adjacent=False)
    upscale_parts(parts, (1280, 1280), 2560, fake_sr)
    assert calls == [(64, 64), (64, 64)], '分散层应各自推理'


def test_group_env_off_reverts_to_per_part(monkeypatch):
    monkeypatch.setenv('SEETHROUGH_SR_GROUP', '0')
    calls = []

    def fake_sr(ext, size):
        calls.append(ext.shape[:2])
        return np.full((size[0], size[1], 3), 0.3, np.float32)

    upscale_parts(_pair(True), (1280, 1280), 2560, fake_sr)
    assert calls == [(64, 64), (64, 64)], '关掉开关即旧行为'


def test_hair_front_back_are_never_merged(monkeypatch):
    '''hairf/hairb 是不同深度层(无 -r/-l 后缀),即使相邻也不合并。'''
    monkeypatch.setenv('SEETHROUGH_SR_GROUP', '1')
    hf, hb = _part(64, 64, seed=3), _part(64, 64, seed=4)
    hf['tag'] = 'hairf'
    hf['xyxy'] = [100, 200, 164, 264]
    hb['tag'] = 'hairb'
    hb['xyxy'] = [164, 200, 228, 264]
    calls = []
    upscale_parts({'hairf': hf, 'hairb': hb}, (1280, 1280), 2560,
                  lambda e, s: (calls.append(e.shape[:2]),
                                np.full((s[0], s[1], 3), 0.3, np.float32))[1])
    assert calls == [(64, 64), (64, 64)]


def test_group_skips_transparent_member_and_counts_only_sr_parts(monkeypatch):
    '''组内全透明成员不进模型,n 只统计走模型的部件。'''
    monkeypatch.setenv('SEETHROUGH_SR_GROUP', '1')
    parts = _pair(True)
    parts['legwear-l']['img'][..., 3] = 0  # 左半全透明:只剩右半走模型
    notes = []
    upscale_parts(parts, (1280, 1280), 2560,
                  lambda e, s: np.full((s[0], s[1], 3), 0.3, np.float32),
                  progress_cb=notes.append)
    assert notes == ['部件 1/1']
