"""组装 Windows 一键分发包(标准库)。

产物: dist/see-through-fast-bundle-<日期>.zip
内容: uv.exe + 全部源码(含 examples/docs/tests)+ 三个 bat(install_env/download_models/start)
不含: Python 环境(.venv)、模型权重(models)、运行产物、.git

uv.exe 优先取仓库根下已有的 ./uv.exe,否则依次从 GitHub / gh-proxy 代理下载
(只保留 uv.exe 本体,uvx/uvw 不带)。

用法:
  python tools/build_bundle.py            组装并打印体积与 SHA-256
  python tools/build_bundle.py --no-zip   只生成 dist/stage/ 目录,不打包
"""
import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UV_ZIP_URLS = (
    'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip',
    'https://gh-proxy.com/https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip',
)

# 打包白名单(相对仓库根)
INCLUDE_DIRS = ('seethrough', 'utils', 'annotators', 'modules', 'tools',
                'constraints', 'examples', 'docs', 'tests')
EXCLUDE_DIR_PARTS = {'__pycache__', '.pytest_cache', '.git', 'node_modules'}


def _include_file(path, root):
    rel = path.relative_to(root)
    if path.is_dir():
        return path.name in INCLUDE_DIRS and path.name not in EXCLUDE_DIR_PARTS
    return True


def stage_tree(stage):
    copied = 0
    for name in INCLUDE_DIRS:
        src = ROOT / name
        if not src.is_dir():
            continue
        for path in sorted(src.rglob('*')):
            if any(part in EXCLUDE_DIR_PARTS or part.endswith('.pyc') for part in path.parts):
                continue
            if path.is_dir():
                continue
            dest = stage / name / path.relative_to(src)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
            copied += 1
    for path in sorted(ROOT.iterdir()):
        if not path.is_file():
            continue
        if path.name in ('uv.exe', 'uvx.exe', 'uvw.exe', 'uv.zip') or path.name.startswith('_cu_tmp'):
            continue
        if path.suffix == '.pyc':
            continue
        shutil.copy2(path, stage / path.name)
        copied += 1
    return copied


def ensure_uv(stage):
    '''返回包内 uv.exe 路径;缺失时下载(只保留 uv.exe)。'''
    local = ROOT / 'uv.exe'
    if local.is_file() and local.stat().st_size > 1_000_000:
        shutil.copy2(local, stage / 'uv.exe')
        return local
    for url in UV_ZIP_URLS:
        try:
            print(f'下载 uv: {url}')
            zip_path = ROOT / 'uv_download.zip'
            with urllib.request.urlopen(url, timeout=120) as r, open(zip_path, 'wb') as f:
                shutil.copyfileobj(r, f)
            with zipfile.ZipFile(zip_path) as zf:
                uv_entry = next(e for e in zf.namelist() if e.split('/')[-1] == 'uv.exe')
                with zf.open(uv_entry) as src, open(stage / 'uv.exe', 'wb') as out:
                    shutil.copyfileobj(src, out)
            zip_path.unlink()
            return stage / 'uv.exe'
        except Exception as e:
            print(f'  失败: {e}', file=sys.stderr)
    print('错误: uv.exe 缺失且自动下载失败。请手动把 uv.exe 放到仓库根后重跑'
          '(https://github.com/astral-sh/uv/releases 选 uv-x86_64-pc-windows-msvc.zip)。',
          file=sys.stderr)
    sys.exit(1)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--no-zip', action='store_true', help='只生成 stage 目录')
    args = ap.parse_args(argv)

    dist = ROOT / 'dist'
    stage = dist / 'stage'
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    files = stage_tree(stage)
    uv = ensure_uv(stage)
    missing = [name for name in ('install_env.bat', 'download_models.bat', 'start.bat')
               if not (stage / name).is_file()]
    if missing:
        print(f'错误: 包内缺少 {missing}', file=sys.stderr)
        sys.exit(1)
    missing_md = '快速开始.md'
    if not (stage / missing_md).is_file():
        print(f'警告: 包内缺少 {missing_md}(快速开始说明)', file=sys.stderr)

    total = sum(p.stat().st_size for p in stage.rglob('*') if p.is_file())
    if args.no_zip:
        print(f'stage 目录: {stage}  ({files} 个源码文件,合计 {total / 1024 ** 2:.1f} MB)')
        return 0

    stamp = datetime.now().strftime('%Y%m%d')
    zip_path = dist / f'see-through-fast-bundle-{stamp}.zip'
    top = 'see-through-fast'
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(stage.rglob('*')):
            if path.is_file():
                zf.write(path, (Path(top) / path.relative_to(stage)).as_posix())
    size = zip_path.stat().st_size
    print(f'一键包: {zip_path}')
    print(f'体积: {size / 1024 ** 2:.1f} MB  ·  SHA-256: {sha256(zip_path)}')
    print(f'内容: uv.exe({uv.stat().st_size / 1024 ** 2:.1f} MB)+ {files} 个源码文件(未压缩 {total / 1024 ** 2:.1f} MB)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
