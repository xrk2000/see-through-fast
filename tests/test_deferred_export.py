"""按需导出(web.deferred.export_from_manifest)的单元测试。

覆盖:请求校验、命名、默认导出复用(noop)、超分路径跳过模型、
PSD/深度 PSD/JSON 三件套产物、z 序(按清单顺序——查看器「保存」
调整过的 z 序由此生效,dump_psd_outputs 不再内部按深度中位数重排)。
"""
import json

import numpy as np
import pytest
from PIL import Image
from psd_tools import PSDImage

from seethrough.web.deferred import export_from_manifest, export_output_names, normalize_export_request


def _make_job(tmp_path, frame=(1280, 1280), nparts=2):
    '''构造一个最小任务目录:out/stage3_parts/<src>/{manifest,frame,*.png}'''
    job_dir = tmp_path / 'job'
    parts_dir = job_dir / 'out' / 'stage3_parts' / 'sample'
    parts_dir.mkdir(parents=True)
    manifest, zlines = [], []
    for i in range(nparts):
        img = np.zeros((64, 64, 4), np.uint8)
        img[..., :3] = 200 + i
        img[..., 3] = 255
        depth = np.full((64, 64), 40 * i, np.uint8)
        Image.fromarray(img, 'RGBA').save(parts_dir / f'{i:02d}_part.png')
        Image.fromarray(depth, 'L').save(parts_dir / f'{i:02d}_depth.png')
        manifest.append({'i': i, 'tag': f'part{i}', 'file': f'{i:02d}_part.png',
                         'dfile': f'{i:02d}_depth.png', 'median': 1.0 - 0.5 * i,
                         'xyxy': [100 + 100 * i, 200 + 100 * i, 164 + 100 * i, 264 + 100 * i]})
    (parts_dir / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    (parts_dir / 'frame.json').write_text(json.dumps(list(frame)), encoding='utf-8')
    return job_dir


def _sr_parts_dir(tmp_path, parts_name):
    return tmp_path / 'job' / 'out' / 'stage3_parts' / parts_name


def test_normalize_export_request_rejects_bad_values():
    for bad in ('abc', None, -64, 65, 8192 + 64):
        with pytest.raises(ValueError):
            normalize_export_request(bad, 'off')
    assert normalize_export_request('2048', 'cugan') == (2048, 'cugan')
    assert normalize_export_request(0, 'off') == (0, 'off'), '0 是同推理分辨率哨兵'
    with pytest.raises(ValueError):
        normalize_export_request(0, 'realesrgan')
    with pytest.raises(ValueError):
        normalize_export_request(2048, 'realesrgan')
    # SeedVR2 上限 4096:8192 实测子进程显存/整机内存崩溃
    with pytest.raises(ValueError, match='SeedVR2'):
        normalize_export_request(8192, 'seedvr2')
    assert normalize_export_request(8192, 'cugan') == (8192, 'cugan')
    assert normalize_export_request(8192, 'off') == (8192, 'off')
    assert normalize_export_request(4096, 'seedvr2') == (4096, 'seedvr2')


def test_export_output_names():
    assert export_output_names('sample', 1280, 'off', True)['psd'] == 'sample.psd'
    assert export_output_names('sample', 2048, 'off', False)['psd'] == 'sample_2048.psd'
    assert export_output_names('sample', 4096, 'seedvr2', False)['psd'] == 'sample_4096_seedvr2.psd'


def test_export_from_manifest_lanczos_writes_triple(tmp_path):
    job_dir = _make_job(tmp_path)
    result = export_from_manifest(str(job_dir), 'sample', 2560)
    assert result['upscaler'] == 'off' and result['noop'] is False
    psd = PSDImage.open(result['psd'])
    assert psd.size == (2560, 2560)
    names = [layer.name for layer in psd]
    assert names == ['part0', 'part1'], 'z 序 = 清单顺序(此 fixture part0 median=1.0 恰好在前)'
    # 部件层保留裁剪尺寸(64→128,放大 2x),坐标随画布缩放;画布本身 2560
    assert np.array(psd[0].topil()).shape[:2] == (128, 128)
    assert (psd[0].left, psd[0].top) == (200, 400), 'xyxy 缩放 2x:100,200 → 200,400'
    depth = PSDImage.open(result['depth'])
    assert depth.size == (2560, 2560)
    meta = json.loads((tmp_path / 'job' / 'out' / 'sample_2560.psd.json').read_text(encoding='utf-8'))
    assert meta['frame_size'] == [2560, 2560]
    assert set(meta['parts']) == {'part0', 'part1'}
    assert 'img' not in meta['parts']['part0'] and 'depth' not in meta['parts']['part0']
    # 重采样部件集落盘:部件查看器可直接打开,frame.json 支持链式再导出
    assert result['parts_name'] == 'sample__2560'
    pdir = _sr_parts_dir(tmp_path, 'sample__2560')
    assert (pdir / 'manifest.json').is_file() and (pdir / 'frame.json').is_file()
    assert json.loads((pdir / 'frame.json').read_text(encoding='utf-8')) == [2560, 2560]
    sm = json.loads((pdir / 'manifest.json').read_text(encoding='utf-8'))
    assert [m['tag'] for m in sm] == ['part0', 'part1']
    assert sm[0]['xyxy'] == [200, 400, 328, 528], 'manifest xyxy 随画布缩放'
    from PIL import Image as PILImage
    assert PILImage.open(pdir / sm[0]['file']).size == (128, 128), '部件 PNG 为放大后尺寸'
    assert PILImage.open(pdir / sm[0]['dfile']).size == (128, 128)


def test_export_from_manifest_respects_saved_zorder(tmp_path):
    '''用户在查看器调整 z 序并「保存」后(manifest 重排),超分/导出 PSD 的
    图层顺序 = 清单顺序,dump_psd_outputs 不再按深度中位数内部重排'''
    job_dir = _make_job(tmp_path)
    mp = job_dir / 'out' / 'stage3_parts' / 'sample' / 'manifest.json'
    manifest = json.loads(mp.read_text(encoding='utf-8'))
    # 模拟查看器「保存」:倒序重排并把 i 重新编号(part1 median=0.5 在前)
    reordered = [dict(manifest[1], i=0), dict(manifest[0], i=1)]
    mp.write_text(json.dumps(reordered), encoding='utf-8')
    result = export_from_manifest(str(job_dir), 'sample', 2560)
    psd = PSDImage.open(result['psd'])
    assert [layer.name for layer in psd] == ['part1', 'part0'], 'PSD 图层顺序 = 清单(用户 z 序)'
    depth = PSDImage.open(result['depth'])
    assert [layer.name for layer in depth] == ['part1', 'part0'], '深度 PSD 同为清单顺序'
    sm = json.loads((_sr_parts_dir(tmp_path, 'sample__2560') / 'manifest.json').read_text(encoding='utf-8'))
    assert [m['tag'] for m in sm] == ['part1', 'part0'], '部件集 manifest 同为清单顺序'


def test_export_from_manifest_default_reuses_existing_psd(tmp_path):
    job_dir = _make_job(tmp_path)
    # 任务完成时已产出推理分辨率 PSD:同尺寸无超分导出直接复用,不重复写盘
    psd_path = job_dir / 'out' / 'sample.psd'
    PSDImage.new('RGBA', (1280, 1280)).save(str(psd_path))
    result = export_from_manifest(str(job_dir), 'sample', 1280)
    assert result['noop'] is True and result['seconds'] == 0.0
    assert result['psd'] == str(psd_path)
    assert result['parts_name'] is None, '复用不产生新部件集'
    # 0 哨兵 = 同推理分辨率:同样复用
    result = export_from_manifest(str(job_dir), 'sample', 0)
    assert result['noop'] is True and result['size'] == 1280
    assert result['parts_name'] is None


def test_export_from_manifest_zero_sentinel_with_upscaler(tmp_path, monkeypatch):
    # 0 + 超分:目标解析为 frame 边长,不大于推理画布 → 不装模型,输出带后缀文件
    job_dir = _make_job(tmp_path)
    calls = []
    monkeypatch.setattr('seethrough.sr_common.load_export_upscaler',
                        lambda upscaler, model_dir=None, log_cb=None: calls.append(upscaler))
    result = export_from_manifest(str(job_dir), 'sample', 0, 'cugan')
    assert calls == [] and result['size'] == 1280 and result['noop'] is False
    assert result['psd'].endswith('sample_1280_cugan.psd')
    assert PSDImage.open(result['psd']).size == (1280, 1280)
    assert result['parts_name'] is None, '同尺寸不算重采样,不写部件集'


def test_export_from_manifest_downscale_skips_upscaler(tmp_path, monkeypatch):
    job_dir = _make_job(tmp_path)
    calls = []

    def fake_load(upscaler, model_dir=None, log_cb=None):
        calls.append(upscaler)
        return None, None, 'fake'

    monkeypatch.setattr('seethrough.sr_common.load_export_upscaler', fake_load)
    result = export_from_manifest(str(job_dir), 'sample', 1024, 'seedvr2')
    assert calls == [], '目标不大于推理画布:不装载超分模型'
    assert PSDImage.open(result['psd']).size == (1024, 1024)
    # 缩小也是重采样:同样写部件集(后缀与 PSD 命名一致,跟随 upscaler 参数)
    assert result['parts_name'] == 'sample__1024_seedvr2'
    assert (_sr_parts_dir(tmp_path, 'sample__1024_seedvr2') / 'manifest.json').is_file()


def test_export_from_manifest_upscale_calls_sr_fn(tmp_path, monkeypatch):
    job_dir = _make_job(tmp_path)
    seen = []

    def fake_load(upscaler, model_dir=None, log_cb=None):
        seen.append(upscaler)

        def sr_fn(ext, size):
            th, tw = size
            return np.full((th * 4, tw * 4, 3), 0.5, np.float32)

        return sr_fn, None, 'fake'

    monkeypatch.setattr('seethrough.sr_common.load_export_upscaler', fake_load)
    result = export_from_manifest(str(job_dir), 'sample', 2560, 'cugan')
    assert seen == ['cugan']
    psd = PSDImage.open(result['psd'])
    assert psd.size == (2560, 2560)
    assert result['label'] == 'fake' and result['upscaler'] == 'cugan'
    assert result['parts_name'] == 'sample__2560_cugan', '部件集目录名带超分后缀'
    assert (_sr_parts_dir(tmp_path, 'sample__2560_cugan') / 'manifest.json').is_file()


def test_export_from_manifest_requires_frame_and_manifest(tmp_path):
    job_dir = _make_job(tmp_path)
    (job_dir / 'out' / 'stage3_parts' / 'sample' / 'frame.json').unlink()
    with pytest.raises(FileNotFoundError, match='frame.json'):
        export_from_manifest(str(job_dir), 'sample', 2048)
    (job_dir / 'out' / 'stage3_parts' / 'sample' / 'manifest.json').unlink()
    with pytest.raises(FileNotFoundError, match='清单'):
        export_from_manifest(str(job_dir), 'sample', 2048)


def test_export_reports_part_progress_and_passes_log_cb(tmp_path, monkeypatch):
    '''部件级进度 + log_cb 贯通:模型超分每个部件前上报「部件 i/n」,
    log_cb 原样交给装载函数(子进程日志 → 任务日志)。'''
    job_dir = _make_job(tmp_path)
    notes, log_lines = [], []

    def fake_load(upscaler, model_dir=None, log_cb=None):
        if log_cb is not None:
            log_cb('Loading model_weight: fake')
            log_cb('fake ready')
        return (lambda ext, size: np.full((size[0], size[1], 3), 0.5, np.float32)), None, 'fake'

    monkeypatch.setattr('seethrough.sr_common.load_export_upscaler', fake_load)
    result = export_from_manifest(str(job_dir), 'sample', 2560, 'seedvr2',
                                  progress_cb=notes.append, log_cb=log_lines.append)
    assert result['label'] == 'fake'
    assert log_lines == ['Loading model_weight: fake', 'fake ready']
    # 2 个部件(均有 alpha)→ 每件一条「部件 i/2」;夹在读取/装载与放大阶段提示之间
    part_notes = [n for n in notes if n.startswith('部件 ')]
    assert part_notes == ['部件 1/2', '部件 2/2']
    assert notes[0] == '读取部件' and '装载超分模型(seedvr2)' in notes


def test_export_part_progress_counts_only_alpha_parts(tmp_path, monkeypatch):
    '''无 alpha(全透明)部件不走模型超分,不应计入「部件 i/n」的分母。'''
    job_dir = _make_job(tmp_path, nparts=2)
    parts_dir = job_dir / 'out' / 'stage3_parts' / 'sample'
    # 把 part1 改成全透明:模型超分只服务 part0
    transparent = np.zeros((64, 64, 4), np.uint8)
    Image.fromarray(transparent, 'RGBA').save(parts_dir / '01_part.png')
    notes = []
    monkeypatch.setattr('seethrough.sr_common.load_export_upscaler',
                        lambda upscaler, model_dir=None, log_cb=None:
                        (lambda ext, size: np.full((size[0], size[1], 3), 0.5, np.float32),
                         None, 'fake'))
    export_from_manifest(str(job_dir), 'sample', 2560, 'seedvr2',
                         progress_cb=notes.append)
    assert [n for n in notes if n.startswith('部件 ')] == ['部件 1/1']
