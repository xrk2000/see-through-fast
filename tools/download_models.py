"""一键下载模型(配合 download_models.bat / 一键包)。

仓库 ID 与目录规则复用 seethrough.model_store(与 WebUI/CLI 的自动下载完全一致),
默认走 ModelScope;LaMa 补全权重(头发前后拆分用)默认一并下载,源可用
环境变量 SEETHROUGH_LAMA_URL 覆盖(默认 hf-mirror,国内可用)。

用法:
  python tools/download_models.py --set nf4   只下 NF4 对(约 5.4 GB)
  python tools/download_models.py --set bf16  只下 bf16 对(约 12.8 GB)
  python tools/download_models.py --set both  两套都下(约 17.8 GB)
  python tools/download_models.py --set lama  只下 LaMa(约 195 MB)
  选项: --no-lama 跳过 LaMa(默认会下) / --dry-run 只打印计划
"""
import argparse
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO_SETS = {
    'nf4': ('seethroughv0.0.2_layerdiff3d_nf4', 'seethroughv0.0.1_marigold_nf4'),
    'bf16': ('seethroughv0.0.2_layerdiff3d', 'seethroughv0.0.1_marigold'),
}
REPO_SETS['both'] = REPO_SETS['bf16'] + REPO_SETS['nf4']

# 与 utils/torchcv.py -> annotators.lama_inpainter 的懒下载同一权重;
# 预取到 torch hub 缓存后,运行时不再联网
LAMA_FILE = 'lama_large_512px.ckpt'
LAMA_DEFAULT_URL = 'https://hf-mirror.com/dreMaz/AnimeMangaInpainting/resolve/main/' + LAMA_FILE
LAMA_URL_ENV = 'SEETHROUGH_LAMA_URL'


def lama_url():
    return os.environ.get(LAMA_URL_ENV) or LAMA_DEFAULT_URL


def lama_target():
    return Path.home() / '.cache' / 'torch' / 'hub' / 'checkpoints' / LAMA_FILE


def _repo_dirs(model_dir, names):
    return [Path(model_dir) / n for n in names]


def dir_size_gb(path):
    total = sum(f.stat().st_size for f in Path(path).rglob('*') if f.is_file())
    return total / 1024 ** 3


def plan(model_dir, repo_names, with_lama):
    '''返回 [(动作, 目标路径, 说明)] 列表,供执行与 dry-run 展示。'''
    actions = []
    for local in _repo_dirs(model_dir, repo_names):
        if local.is_dir() and any(local.iterdir()):
            actions.append(('skip', local, f'已存在,跳过({dir_size_gb(local):.1f} GB)'))
        else:
            actions.append(('repo', local, 'ModelScope 下载'))
    if with_lama:
        t = lama_target()
        if t.is_file() and t.stat().st_size > 0:
            actions.append(('skip', t, f'已存在,跳过({t.stat().st_size / 1024 ** 2:.0f} MB)'))
        else:
            actions.append(('lama', t, f'下载 {lama_url()}'))
    return actions


def download_repo(name, local_dir, source='modelscope'):
    from seethrough.model_store import REPO_IDS
    try:
        from modelscope import snapshot_download
    except ImportError:
        print(f'错误: 未安装 modelscope 包(先运行 install_env.bat,或手动: pip install modelscope)',
              file=sys.stderr)
        sys.exit(1)
    repo_id = REPO_IDS[source][name]
    print(f'  下载 {repo_id} -> {local_dir} (可中断,重跑续下) ...')
    snapshot_download(repo_id, local_dir=str(local_dir))


def download_lama(target, url):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix('.part')
    print(f'  下载 LaMa 补全权重 -> {target} ({url})')
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, 'wb') as f:
        total = int(r.headers.get('Content-Length') or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f'\r  进度 {done / 1048576:.0f}/{total / 1048576:.0f} MB', end='', flush=True)
    print()
    tmp.replace(target)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--set', required=True, choices=('nf4', 'bf16', 'both', 'lama'))
    ap.add_argument('--no-lama', action='store_true', help='跳过 LaMa 权重(默认下载)')
    ap.add_argument('--source', default='modelscope', choices=('modelscope', 'hf'),
                    help='Diffusers 仓库下载源(默认 modelscope)')
    ap.add_argument('--model-dir', default=None, help='覆盖模型根目录(默认 models/SeeThrough)')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args(argv)

    from seethrough.model_store import resolve_model_dir
    model_dir, origin = resolve_model_dir(args.model_dir)

    if args.set == 'lama':
        repo_names, with_lama = (), True
    else:
        repo_names, with_lama = REPO_SETS[args.set], not args.no_lama

    actions = plan(model_dir, repo_names, with_lama)
    print(f'模型根目录: {model_dir}  ({origin})')
    for kind, path, note in actions:
        tag = '跳过' if kind == 'skip' else ('仓库' if kind == 'repo' else 'LaMa')
        print(f'  [{tag}] {path}  {note}')
    if args.dry_run:
        print('(dry-run) 未执行下载')
        return 0

    ok = True
    for kind, path, _ in actions:
        if kind == 'skip':
            continue
        try:
            if kind == 'repo':
                download_repo(path.name, path, args.source)
            else:
                download_lama(path, lama_url())
        except Exception as e:
            ok = False
            print(f'  失败: {path} -> {e}', file=sys.stderr)
    if not ok:
        print('有仓库下载失败:修复网络后重跑即可(已完成的会自动跳过)。', file=sys.stderr)
        return 1
    print('模型下载完成。现在可以运行 start.bat 启动 WebUI。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
