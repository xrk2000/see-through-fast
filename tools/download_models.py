"""一键下载模型(配合 download_models.bat / 一键包)。

仓库 ID 与目录规则复用 seethrough.model_store(与 WebUI/CLI 的自动下载完全一致),
默认走 ModelScope;LaMa 补全权重(头发前后拆分用)默认一并下载,源可用
环境变量 SEETHROUGH_LAMA_URL 覆盖(默认 ModelScope，备用 hf-mirror)。

用法:
  python tools/download_models.py --set nf4   只下 NF4 对(约 5.4 GB)
  python tools/download_models.py --set bf16  只下 bf16 对(约 12.8 GB)
  python tools/download_models.py --set both  两套都下(约 17.8 GB)
  python tools/download_models.py --set lama  只下 LaMa(约 195 MB)
  python tools/download_models.py --set sr    只下 Real-CUGAN 超分权重(约 6 MB,可选)
  选项: --no-lama 跳过 LaMa(默认会下) / --dry-run 只打印计划
"""
import argparse
import ssl
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seethrough.lama_weights import LAMA_SHA256, download_lama, lama_target, lama_url, valid_lama_file
from seethrough.sr_weights import CUGAN_SHA256, download_cugan, cugan_target, valid_cugan_file

REPO_SETS = {
    'nf4': ('seethroughv0.0.2_layerdiff3d_nf4', 'seethroughv0.0.1_marigold_nf4'),
    'bf16': ('seethroughv0.0.2_layerdiff3d', 'seethroughv0.0.1_marigold'),
}
REPO_SETS['both'] = REPO_SETS['bf16'] + REPO_SETS['nf4']

def _repo_dirs(model_dir, names):
    return [Path(model_dir) / n for n in names]


def dir_size_gb(path):
    total = sum(f.stat().st_size for f in Path(path).rglob('*') if f.is_file())
    return total / 1024 ** 3


def plan(model_dir, repo_names, with_lama, with_sr=False):
    '''返回 [(动作, 目标路径, 说明)] 列表,供执行与 dry-run 展示。'''
    actions = []
    for local in _repo_dirs(model_dir, repo_names):
        if local.is_dir() and any(local.iterdir()):
            actions.append(('skip', local, f'已存在,跳过({dir_size_gb(local):.1f} GB)'))
        else:
            actions.append(('repo', local, 'ModelScope 下载'))
    if with_lama:
        t = lama_target()
        if valid_lama_file(t):
            actions.append(('skip', t, f'已存在,跳过({t.stat().st_size / 1024 ** 2:.0f} MB)'))
        else:
            actions.append(('lama', t, f'下载 {lama_url()}'))
    if with_sr:
        t = cugan_target(model_dir)
        if valid_cugan_file(t):
            actions.append(('skip', t, f'已存在,跳过({t.stat().st_size / 1024 ** 2:.0f} MB)'))
        else:
            actions.append(('sr', t, 'ModelScope 下载(可选超分)'))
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('preset', nargs='?', choices=('nf4', 'bf16', 'both', 'lama', 'sr'))
    ap.add_argument('--set', choices=('nf4', 'bf16', 'both', 'lama', 'sr'))
    ap.add_argument('--no-lama', action='store_true', help='跳过 LaMa 权重(默认下载)')
    ap.add_argument('--source', default='modelscope', choices=('modelscope', 'hf'),
                    help='Diffusers 仓库下载源(默认 modelscope)')
    ap.add_argument('--model-dir', default=None, help='覆盖模型根目录(默认 models/SeeThrough)')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args(argv)
    if args.set and args.preset:
        ap.error('请只指定一套模型')
    args.set = args.set or args.preset
    if not args.set:
        from seethrough.runtime.hardware import recommend_config
        try:
            vram_gb = recommend_config()['vram_gb']
        except (ImportError, OSError, RuntimeError):
            vram_gb = 0  # dry-run also works before the CUDA environment is installed
        default = '2' if vram_gb >= 12 else '1'
        print('请选择要下载的模型（括号内为下载体积）：\n  1) NF4 对（约 5.4 GB，显存 <12 GB 或优先省显存时推荐）\n'
              '  2) bf16 对（约 12.8 GB，显存 ≥12 GB 推荐。12 GB 建议开启图层低显存模式）\n'
              '  3) 两套都下（约 17.8 GB）\n  4) 仅 LaMa（约 195 MB，头发前后拆分）\n'
              '  5) 仅 Real-CUGAN 超分权重（约 6 MB，可选，导出超分用）')
        choice = input(f'输入数字 [默认 {default}]: ').strip() or default
        args.set = {'1': 'nf4', '2': 'bf16', '3': 'both', '4': 'lama', '5': 'sr'}.get(choice)
        if not args.set:
            ap.error('请输入 1 到 5')

    from seethrough.model_store import resolve_model_dir
    model_dir, origin = resolve_model_dir(args.model_dir)

    if args.set == 'lama':
        repo_names, with_lama, with_sr = (), True, False
    elif args.set == 'sr':
        repo_names, with_lama, with_sr = (), False, True
    else:
        repo_names, with_lama, with_sr = REPO_SETS[args.set], not args.no_lama, False

    actions = plan(model_dir, repo_names, with_lama, with_sr)
    print(f'模型根目录: {model_dir}  ({origin})')
    for kind, path, note in actions:
        tag = {'skip': '跳过', 'repo': '仓库', 'lama': 'LaMa', 'sr': 'Real-CUGAN'}[kind]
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
            elif kind == 'lama':
                download_lama(path, lama_url())
            elif kind == 'sr':
                download_cugan(path)
        except Exception as e:
            ok = False
            print(f'  失败: {path} -> {e}', file=sys.stderr)
            if isinstance(getattr(e, 'reason', e), ssl.SSLCertVerificationError):
                print('请检查系统时间及 HTTPS 代理的受信任根证书。', file=sys.stderr)
                if kind == 'lama':
                    print(f'也可用浏览器从 {lama_url()} 下载，核对 SHA-256 {LAMA_SHA256} 后放到 {path}。', file=sys.stderr)
                elif kind == 'sr':
                    print(f'也可用浏览器从 ModelScope 下载，核对 SHA-256 {CUGAN_SHA256} 后放到 {path}。', file=sys.stderr)
    if not ok:
        print('有仓库下载失败:修复网络后重跑即可(已完成的会自动跳过)。', file=sys.stderr)
        return 1
    print('模型下载完成。现在可以运行 start.bat 启动 WebUI。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
