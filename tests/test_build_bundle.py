"""发行包脱敏与分卷逻辑的单元测试(构建机路径不能进入发行包)。"""
import zipfile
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
    (root / 'media').mkdir()
    (root / 'media' / 'demo.mp4').write_bytes(b'video')      # 宣传素材不进包

    stage = tmp_path / 'stage'
    stage.mkdir()
    bb.stage_tree(stage, root=root)
    staged = {p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file()}

    assert 'README.md' in staged
    assert 'docs/configuration.md' in staged
    assert 'seethrough/engine.py' in staged
    assert 'after_run.log' not in staged
    assert 'media/demo.mp4' not in staged
    assert not (staged & bb.DEV_ONLY_FILES)


def make_full_stage(tmp_path: Path) -> Path:
    '''全量包形态的迷你 stage:源码 + 两个模型仓库 + torch/lib 双类 DLL。'''
    stage = make_stage(tmp_path)
    (stage / 'seethrough').mkdir()
    (stage / 'seethrough' / 'engine.py').write_text('x', encoding='utf-8')
    torch_lib = stage / '.venv' / 'Lib' / 'site-packages' / 'torch' / 'lib'
    torch_lib.mkdir(parents=True)
    (torch_lib / 'cublas64_12.dll').write_bytes(b'stub')       # CUDA 供应商 DLL
    (torch_lib / 'torch_cuda.dll').write_bytes(b'stub')        # torch 自身 DLL
    for repo in bb.NF4_REPOS:
        d = stage / 'models' / 'SeeThrough' / repo
        d.mkdir(parents=True)
        (d / 'weights.safetensors').write_bytes(b'stub')
    return stage


def test_split_buckets_cover_every_file_exactly_once(tmp_path):
    stage = make_full_stage(tmp_path)
    buckets = bb.split_buckets('nf4')
    labels = [label for label, _desc, _match in buckets]
    assert labels == ['part1-runtime', 'part2-torch-cuda-libs',
                      'part3-layerdiff-model', 'part4-marigold-model']
    assert bb.check_split_coverage(stage, buckets) == []

    # 分桶落点:供应商 DLL 独立成卷,torch 自身 DLL 留在运行环境卷
    assert buckets[1][2]('.venv/Lib/site-packages/torch/lib/cublas64_12.dll')
    assert not buckets[1][2]('.venv/Lib/site-packages/torch/lib/torch_cuda.dll')
    assert not buckets[1][2]('.venv/Lib/site-packages/torch/torch_cuda.dll')

    # models/ 之外的新增内容必须被显式接管,否则分卷会漏文件
    (stage / 'models' / 'lama').mkdir()
    (stage / 'models' / 'lama' / 'big-lama.pt').write_bytes(b'stub')
    assert bb.check_split_coverage(stage, buckets) == ['models/lama/big-lama.pt']


def test_emit_split_writes_valid_disjoint_zips_and_installer(tmp_path):
    stage = make_full_stage(tmp_path)
    dist = tmp_path / 'dist'
    dist.mkdir()
    entries = bb.emit_split(dist, stage, '20261201', 'nf4', 'see-through-fast',
                            max_part_bytes=4 * 1000 ** 3)

    # 四个分卷 + 校验文件 + 安装脚本
    assert [p.name for p, _ in entries] == [
        'see-through-fast-full-20261201.part1-runtime.zip',
        'see-through-fast-full-20261201.part2-torch-cuda-libs.zip',
        'see-through-fast-full-20261201.part3-layerdiff-model.zip',
        'see-through-fast-full-20261201.part4-marigold-model.zip']
    assert (dist / bb.SUMS_NAME).is_file()
    assert (dist / bb.INSTALL_BAT_NAME).is_file()
    assert (dist / bb.INSTALL_PS1_NAME).is_file()

    # 分卷互斥且并集等于 stage;单卷是合法 zip,解包路径带 see-through-fast 前缀
    seen = []
    for zip_path, digest in entries:
        assert bb.sha256(zip_path) == digest
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
        assert names
        assert all(n.startswith('see-through-fast/') for n in names)
        seen += names
    staged = {'see-through-fast/' + p.relative_to(stage).as_posix()
              for p in stage.rglob('*') if p.is_file()}
    assert len(seen) == len(staged)
    assert set(seen) == staged

    # SHA256SUMS 走标准 sha256sum 格式;bat 是 ASCII/CRLF;ps1 带 BOM
    sums = (dist / bb.SUMS_NAME).read_text(encoding='utf-8')
    assert sums == ''.join(f'{digest}  {p.name}\n' for p, digest in entries)
    bat = (dist / bb.INSTALL_BAT_NAME).read_bytes()
    assert b'\r\n' in bat and bat.decode('ascii')
    ps1 = (dist / bb.INSTALL_PS1_NAME).read_bytes()
    assert ps1.startswith(b'\xef\xbb\xbf')          # PS 5.1 依赖 BOM 识别 UTF-8
    assert 'SHA256SUMS' in ps1.decode('utf-8-sig')


def test_emit_split_aborts_when_part_exceeds_limit(tmp_path):
    stage = make_full_stage(tmp_path)
    dist = tmp_path / 'dist'
    dist.mkdir()
    try:
        bb.emit_split(dist, stage, '20261201', 'nf4', 'see-through-fast',
                      max_part_bytes=1024)          # 远小于任何一卷
        raise AssertionError('expected SystemExit')
    except SystemExit as e:
        assert e.code == 1
