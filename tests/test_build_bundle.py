"""发行包脱敏逻辑的单元测试(构建机路径不能进入发行包)。"""
from pathlib import Path

from tools import build_bundle as bb


def make_stage(tmp_path: Path) -> Path:
    stage = tmp_path / 'stage'
    (stage / '.venv' / 'Scripts').mkdir(parents=True)
    (stage / 'python').mkdir()
    (stage / '.venv' / 'pyvenv.cfg').write_text(
        'home = D:\\uv\\python\\cpython-3.12.14-windows-x86_64-none\n'
        'implementation = CPython\nversion_info = 3.12.14\n',
        encoding='utf-8')
    for name in ('python.exe', 'pythonw.exe', 'flask.exe', 'torchrun.exe',
                 'activate', 'activate.bat', 'Activate.ps1'):
        (stage / '.venv' / 'Scripts' / name).write_bytes(b'stub')
    (stage / 'python' / 'python.exe').write_bytes(b'stub')
    (stage / 'start.bat').write_bytes(b'stub')
    return stage


def test_scrub_rewrites_home_and_drops_console_scripts(tmp_path):
    stage = make_stage(tmp_path)
    bb.scrub_stage(stage)

    cfg = (stage / '.venv' / 'pyvenv.cfg').read_text(encoding='utf-8')
    assert 'home = .\\python' in cfg
    assert 'D:\\uv' not in cfg
    assert 'implementation = CPython' in cfg          # 其余键保持原样

    scripts = {p.name for p in (stage / '.venv' / 'Scripts').iterdir()}
    assert scripts == {'python.exe', 'pythonw.exe'}   # 解释器保留,其余清掉
    assert (stage / 'python' / 'python.exe').is_file()


def test_scrub_is_idempotent_and_skips_stage_without_python(tmp_path):
    stage = make_stage(tmp_path)
    bb.scrub_stage(stage)
    bb.scrub_stage(stage)
    assert 'home = .\\python' in (stage / '.venv' / 'pyvenv.cfg').read_text(encoding='utf-8')

    light = tmp_path / 'light'
    (light / '.venv' / 'Scripts').mkdir(parents=True)
    (light / '.venv' / 'pyvenv.cfg').write_text('home = C:\\Python312\n', encoding='utf-8')
    bb.scrub_stage(light)                              # 没有包内 python/ 时不动 home
    assert 'C:\\Python312' in (light / '.venv' / 'pyvenv.cfg').read_text(encoding='utf-8')


def test_verify_clean_flags_local_paths_and_honours_exemptions(tmp_path):
    stage = make_stage(tmp_path)
    bb.scrub_stage(stage)
    (stage / 'seethrough').mkdir()
    # 用工具里的标记常量构造,避免本文件自身含完整特征串(它也会被打进发行包)
    (stage / 'seethrough' / 'leak.py').write_bytes(
        b'ROOT = "' + bb.LOCAL_MARKERS[0] + b'\\\\boom"' + b'\n')

    # 官方第三方二进制里烧录的发布方路径不应误报
    (stage / 'python' / 'python.exe').write_bytes(bb.LOCAL_MARKERS[0])
    (stage / 'uv.exe').write_bytes(bb.LOCAL_MARKERS[0])

    hits = bb.verify_clean(stage)
    assert [h[0] for h in hits] == ['seethrough/leak.py']


def test_verify_clean_passes_on_scrubbed_stage(tmp_path):
    stage = make_stage(tmp_path)
    bb.scrub_stage(stage)
    assert bb.verify_clean(stage) == []


def test_verify_clean_catches_marker_across_chunk_boundary(tmp_path):
    stage = tmp_path / 'stage'
    stage.mkdir()
    marker = bb.LOCAL_MARKERS[0]
    # 把特征串拆到两个 4 MiB 读块之间
    payload = b'x' * ((4 << 20) - len(marker) // 2) + marker + b'y' * 1024
    (stage / 'blob.bin').write_bytes(payload)
    assert [h[0] for h in bb.verify_clean(stage)] == ['blob.bin']


def test_stage_tree_skips_dev_only_docs(tmp_path):
    root = tmp_path / 'root'
    (root / 'docs').mkdir(parents=True)
    (root / 'seethrough').mkdir()
    (root / 'seethrough' / 'engine.py').write_text('x', encoding='utf-8')
    (root / 'docs' / 'configuration.md').write_text('用户文档', encoding='utf-8')
    (root / 'docs' / 'architecture.md').write_text('开发者文档', encoding='utf-8')
    (root / 'docs' / 'benchmarks.md').write_text('开发者文档', encoding='utf-8')
    (root / 'docs' / 'structure_validation.md').write_text('开发者文档', encoding='utf-8')
    (root / 'README.md').write_text('readme', encoding='utf-8')
    (root / 'CHANGELOG.md').write_text('开发者文档', encoding='utf-8')
    (root / 'after_run.log').write_text('运行日志', encoding='utf-8')

    stage = tmp_path / 'stage'
    stage.mkdir()
    bb.stage_tree(stage, root=root)
    staged = {p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file()}

    assert 'README.md' in staged
    assert 'docs/configuration.md' in staged
    assert 'seethrough/engine.py' in staged
    assert 'after_run.log' not in staged
    assert not (staged & bb.DEV_ONLY_FILES)
