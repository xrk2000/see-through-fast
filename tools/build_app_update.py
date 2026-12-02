"""从已发布的程序卷和新版轻量包生成覆盖更新 ZIP，复用完整包的环境和模型。

用法：python tools/build_app_update.py 旧版.part1-runtime.zip 新版轻量包.zip 更新包.zip
也可用旧版单文件完整包作为基线。解压更新包到含 start.bat 的安装目录。
更新按文件新增或替换。旧版独有文件保留。发布者需确认新版兼容基线的依赖与模型。
"""
import argparse
import hashlib
from pathlib import Path, PureWindowsPath
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = 'see-through-fast/'
REQUIRED = {ROOT + name for name in ('start.bat', 'requirements.txt', 'seethrough/__init__.py')}
RESERVED = {'.venv', 'python', 'models', 'output', 'webui_runs'}


def digest(archive, member):
    result = hashlib.sha256()
    with archive.open(member) as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.digest()


def build_update(base_path, target_path, output_path):
    if output_path.resolve() in (base_path.resolve(), target_path.resolve()):
        raise ValueError('输出路径与输入归档重合')
    with ZipFile(base_path) as base, ZipFile(target_path) as target:
        base_names = set(base.namelist())
        if not REQUIRED <= base_names or not REQUIRED <= set(target.namelist()):
            raise ValueError('输入需为包含启动脚本的发行包。分卷版请选择 part1-runtime')
        changed = []
        seen = set()
        for entry in target.infolist():
            if entry.is_dir():
                continue
            name = entry.filename
            rel = name.removeprefix(ROOT)
            parts = rel.split('/')
            if (rel == name or any(p in ('', '.', '..') for p in parts)
                    or '\\' in rel or ':' in rel or PureWindowsPath(rel).is_absolute()
                    or parts[0].lower() in RESERVED or rel.casefold() in seen):
                raise ValueError(f'新版输入需为标准轻量包，发现意外路径 {name}')
            seen.add(rel.casefold())
            if name not in base_names or digest(base, name) != digest(target, entry):
                changed.append((entry, rel))

        # Finish the ZIP before publishing it, so a failed build preserves the last release.
        with TemporaryDirectory(dir=output_path.parent) as work:
            pending = Path(work) / 'update.zip'
            with ZipFile(pending, 'w', compression=ZIP_DEFLATED) as patch:
                for entry, rel in changed:
                    with target.open(entry) as src, patch.open(rel, 'w') as dest:
                        shutil.copyfileobj(src, dest)
            pending.replace(output_path)
    return [rel for _, rel in changed]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('base', 'target', 'output'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    for name in build_update(args.base, args.target, args.output):
        print(name)
