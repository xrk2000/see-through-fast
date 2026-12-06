"""组装 Windows 一键分发包(标准库)。

两档产物:
  轻量包  dist/see-through-fast-bundle-<日期>.zip   (~20 MB)
          uv.exe + 全部源码(含 examples/docs/tests)+ 三个 bat;
          目标机三步双击自装(install_env.bat → download_models.bat → start.bat)
  全量包  dist/see-through-fast-full-<日期>.zip     (~10 GB,开箱即用)
          轻量包内容 + .venv(cu128 完整环境)+ python/(独立 CPython)+
          models/SeeThrough 的 NF4 对;解压后直接 start.bat
  全量分卷 dist/see-through-fast-full-<日期>.part{1..4}-*.zip
          --split:同一 stage 拆成 4 个独立 zip(运行环境 / torch 的 CUDA 供应商 DLL /
          layerdiff 模型 / marigold 模型),单卷 ≤ --max-part-gb(默认 4 GB 十进制);
          附带 install_parts.bat/.ps1(收件方双击即校验 SHA-256 并依次解压)与
          SHA256SUMS.txt(损坏时只需重传对应分卷)。内容与单文件全量包完全一致。

全量包说明:
  - CUDA 运行时选 cu128:40/50 系通吃(驱动 >=572.16;50 系在该驱动以下本就无法工作),
    不内置驱动(CUDA 运行时已随 torch 轮子打包;驱动只需"够新",前向兼容)。
  - .venv 可移植:start.bat 首启把 pyvenv.cfg 的 home 改写到包内 python/ 绝对路径,
    解压到任意目录可用。

uv.exe 优先取仓库根下已有的 ./uv.exe,否则依次从 GitHub / gh-proxy 代理下载
(只保留 uv.exe 本体,uvx/uvw 不带)。

用法:
  python tools/build_bundle.py                       轻量包
  python tools/build_bundle.py --full --venv <dir> --python <dir> [--models <dir>]
      全量包;--venv 指向装好的 cu128 环境,--python 指向独立 CPython 安装目录
      (默认自动探测 uv 托管的 cpython-3.12),--models 默认取仓库 models/SeeThrough
  python tools/build_bundle.py --full --split        全量包拆 4 个分卷(附安装脚本)
  python tools/build_bundle.py --no-zip              只生成 stage 目录,不打包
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

# 仅本机保留的开发者文档(见 .gitignore):不进分发包
DEV_ONLY_FILES = {
    'CHANGELOG.md',
    'docs/architecture.md',
    'docs/benchmarks.md',
    'docs/structure_validation.md',
}


def _include_file(path, root):
    rel = path.relative_to(root)
    if path.is_dir():
        return path.name in INCLUDE_DIRS and path.name not in EXCLUDE_DIR_PARTS
    return True


def stage_tree(stage, root=None):
    root = root or ROOT
    copied = 0
    for name in INCLUDE_DIRS:
        src = root / name
        if not src.is_dir():
            continue
        for path in sorted(src.rglob('*')):
            if any(part in EXCLUDE_DIR_PARTS or part.endswith('.pyc') for part in path.parts):
                continue
            if path.is_dir():
                continue
            rel = (name / path.relative_to(src)).as_posix()
            if rel in DEV_ONLY_FILES:
                continue
            dest = stage / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
            copied += 1
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        if path.name in ('uv.exe', 'uvx.exe', 'uvw.exe', 'uv.zip', 'uv_download.zip'):
            continue
        if path.name.startswith('_cu_tmp'):
            continue
        if path.suffix == '.pyc':
            continue
        if path.suffix == '.log':
            continue
        if path.suffix == '.new':  # update.bat.new 等暂存文件不进包
            continue
        if path.name in DEV_ONLY_FILES:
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


# 不可压缩成员(safetensors/图片/已压缩二进制):存储,不 deflate
STORED_SUFFIXES = {'.safetensors', '.png', '.jpg', '.jpeg', '.psd', '.zip',
                   '.whl', '.dll', '.pyd'}

NF4_REPOS = ('seethroughv0.0.2_layerdiff3d_nf4', 'seethroughv0.0.1_marigold_nf4')
BF16_REPOS = ('seethroughv0.0.2_layerdiff3d', 'seethroughv0.0.1_marigold')

# ---- 全量分卷(--split) ----
SUMS_NAME = 'SHA256SUMS.txt'
INSTALL_BAT_NAME = 'install_parts.bat'
INSTALL_PS1_NAME = 'install_parts.ps1'

_TORCH_LIB_PREFIX = '.venv/Lib/site-packages/torch/lib/'
# CUDA 供应商运行时 DLL(cuBLAS/cuDNN/cusparse 等,~3.2 GB,torch 自身 DLL 不在此列)。
# torch 升级改变了 DLL 命名时,coverage 检查不会漏文件,但单卷体积可能超标并被
# max-part-gb 拦下——届时更新这份前缀表即可。
CUDA_DLL_PREFIXES = ('cublas', 'cudart', 'cudnn', 'cusolver', 'cusparse',
                     'cufft', 'curand', 'nvrtc', 'nvjitlink', 'nvfuser', 'nv')


def _is_torch_cuda_dll(rel):
    if not rel.startswith(_TORCH_LIB_PREFIX):
        return False
    name = rel.rsplit('/', 1)[-1].lower()
    return name.startswith(CUDA_DLL_PREFIXES)


def split_buckets(model_set):
    '''全量包分卷定义:[(标签, 中文说明, 相对路径谓词)]。

    每卷一个独立 zip;谓词必须恰好覆盖 stage 全部文件(check_split_coverage 把关),
    路径互斥且顺序即解压顺序(先程序后模型)。单卷体积由 --max-part-gb 把关(默认
    4 GB,十进制),当前布局的实测最大卷是 layerdiff 模型卷。'''
    repos = NF4_REPOS if model_set == 'nf4' else BF16_REPOS
    return (
        ('part1-runtime', '程序与运行环境(源码 + .venv 除 CUDA 供应商 DLL + 独立 CPython,不含模型)',
         lambda rel: not rel.startswith('models/') and not _is_torch_cuda_dll(rel)),
        ('part2-torch-cuda-libs', 'CUDA 供应商运行时 DLL(torch/lib 下 cuBLAS/cuDNN 等)',
         _is_torch_cuda_dll),
        ('part3-layerdiff-model', f'模型卷 1/2:{repos[0]}',
         lambda rel, r=repos[0]: rel.startswith(f'models/SeeThrough/{r}/')),
        ('part4-marigold-model', f'模型卷 2/2:{repos[1]}',
         lambda rel, r=repos[1]: rel.startswith(f'models/SeeThrough/{r}/')),
    )


def check_split_coverage(stage, buckets):
    '''每个 stage 文件必须恰好落在一个分卷;返回违反规则的相对路径列表。'''
    bad = []
    for path in stage.rglob('*'):
        if not path.is_file():
            continue
        rel = path.relative_to(stage).as_posix()
        if sum(1 for _label, _desc, match in buckets if match(rel)) != 1:
            bad.append(rel)
    return bad


def write_zip(zip_path, stage, top, rel_filter=None):
    with zipfile.ZipFile(zip_path, 'w') as zf:
        for path in sorted(stage.rglob('*')):
            if not path.is_file():
                continue
            rel = path.relative_to(stage).as_posix()
            if rel_filter is not None and not rel_filter(rel):
                continue
            compress = (zipfile.ZIP_STORED if path.suffix.lower() in STORED_SUFFIXES
                        else zipfile.ZIP_DEFLATED)
            zf.write(path, (Path(top) / rel).as_posix(),
                     compress_type=compress)


def write_sha256_sums(sums_path, entries):
    '''entries: [(zip 路径, sha256)];写标准 sha256sum 格式("哈希  文件名",LF 行尾)。'''
    lines = [f'{digest}  {zip_path.name}' for zip_path, digest in entries]
    sums_path.write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')


INSTALL_BAT_CONTENT = (
    '@echo off\r\n'
    'rem Full-package split installer: verify SHA-256 then extract the 4 parts.\r\n'
    'rem Keep install_parts.bat / install_parts.ps1 / SHA256SUMS.txt / the 4 part zips\r\n'
    'rem in the same folder, then double-click this file.\r\n'
    'powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_parts.ps1" %*\r\n'
    'pause\r\n'
)

# PS 5.1 无 BOM 会按 ANSI 读脚本,中文输出会乱码 → 这里必须带 BOM 写出(utf-8-sig)
INSTALL_PS1_CONTENT = '''# 全量分卷安装脚本(由 tools/build_bundle.py 生成)。
# 用法:双击 install_parts.bat;或 powershell -NoProfile -ExecutionPolicy Bypass -File install_parts.ps1 [-Cleanup]
# -Cleanup:解压成功后删除 4 个分卷 zip 与 SHA256SUMS.txt(节省磁盘)。
param([switch]$Cleanup)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
Set-Location -LiteralPath $root
$sw = [System.Diagnostics.Stopwatch]::StartNew()

$sumsPath = Join-Path $root 'SHA256SUMS.txt'
if (-not (Test-Path -LiteralPath $sumsPath)) {
    Write-Host '错误: 缺少 SHA256SUMS.txt(它必须与 4 个分卷 zip 放在同一目录)。'
    exit 1
}
$entries = @()
foreach ($line in Get-Content -LiteralPath $sumsPath -Encoding UTF8) {
    if ($line -match '^([0-9a-fA-F]{64})\\s+\\*?(.+?)\\s*$') {
        $entries += [pscustomobject]@{ Hash = $Matches[1].ToLower(); Name = $Matches[2] }
    }
}
if ($entries.Count -eq 0) {
    Write-Host '错误: SHA256SUMS.txt 为空或格式不符(每行应为 "SHA256  文件名")。'
    exit 1
}

$missing = @($entries | Where-Object { -not (Test-Path -LiteralPath (Join-Path $root $_.Name)) })
if ($missing.Count -gt 0) {
    Write-Host '错误: 以下分卷尚未放到本目录,补齐后重跑:'
    foreach ($m in $missing) { Write-Host ('  ' + $m.Name) }
    exit 1
}

Write-Host '第一步: 校验各分卷 SHA-256(大文件约需几十秒)...'
$bad = @()
foreach ($e in $entries) {
    $h = (Get-FileHash -LiteralPath (Join-Path $root $e.Name) -Algorithm SHA256).Hash.ToLower()
    if ($h -eq $e.Hash) {
        Write-Host ('  通过: ' + $e.Name)
    } else {
        $bad += $e.Name
        Write-Host ('  不匹配: ' + $e.Name)
    }
}
if ($bad.Count -gt 0) {
    Write-Host '错误: 以上分卷损坏或下载不完整。只需重新下载/上传这些分卷,其余保留,然后重跑本脚本。'
    exit 1
}

$tar = Get-Command tar -ErrorAction SilentlyContinue
foreach ($e in $entries) {
    $p = Join-Path $root $e.Name
    Write-Host ('第二步: 解压 ' + $e.Name + ' ...')
    if ($tar) {
        & $tar -xf $p
        if ($LASTEXITCODE -ne 0) {
            Write-Host '  tar 失败,改用 Expand-Archive(较慢)...'
            Expand-Archive -LiteralPath $p -DestinationPath $root -Force
        }
    } else {
        Expand-Archive -LiteralPath $p -DestinationPath $root -Force
    }
}

$exe = Join-Path $root 'see-through-fast\\start.bat'
if (-not (Test-Path -LiteralPath $exe)) {
    Write-Host '错误: 解压完成,但未找到 see-through-fast\\start.bat。'
    exit 1
}
$sw.Stop()
if ($Cleanup) {
    foreach ($e in $entries) { Remove-Item -LiteralPath (Join-Path $root $e.Name) -Force }
    Remove-Item -LiteralPath $sumsPath -Force
    Write-Host '已清理分卷 zip 与 SHA256SUMS.txt。'
}
Write-Host ''
Write-Host ('完成! 用时 ' + [int]$sw.Elapsed.TotalSeconds + ' 秒。双击 see-through-fast\\start.bat 启动。')
'''


def find_uv_python312():
    '''自动探测 uv 托管的 CPython 3.12 安装目录:优先 venv 的 pyvenv.cfg home,
    其次常见的 uv 托管目录(UV_PYTHON_INSTALL_DIR / %APPDATA%\\uv\\python /
    ~/.local/share/uv/python / ~/uv/python)。'''
    import os
    import re
    env_dir = os.environ.get('UV_PYTHON_INSTALL_DIR')
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir))
    appdata = os.environ.get('APPDATA')
    if appdata:
        candidates.append(Path(appdata) / 'uv' / 'python')
    candidates += [Path.home() / '.local' / 'share' / 'uv' / 'python',
                   Path.home() / 'uv' / 'python']
    for base in candidates:
        if not base.is_dir():
            continue
        for entry in sorted(base.iterdir()):
            if re.match(r'cpython-3\.12[^/]*-windows-x86_64', entry.name) and (entry / 'python.exe').is_file():
                return entry
    return None


def venv_home(venv_dir):
    '''读 .venv/pyvenv.cfg 的 home(venv 解释器副本的 stdlib 来源)。'''
    cfg = venv_dir / 'pyvenv.cfg'
    if not cfg.is_file():
        return None
    for line in cfg.read_text(encoding='utf-8', errors='ignore').splitlines():
        if line.strip().startswith('home'):
            return Path(line.split('=', 1)[1].strip())
    return None


def venv_torch_cuda(venv_dir):
    '''读 .venv 内 torch 的 CUDA 运行时(如 "12.8");读不到返回 None。'''
    import re
    version_py = venv_dir / 'Lib' / 'site-packages' / 'torch' / 'version.py'
    if not version_py.is_file():
        return None
    m = re.search(r"^cuda:\s*Optional\[str\]\s*=\s*'([^']+)'",
                  version_py.read_text(encoding='utf-8', errors='ignore'), re.MULTILINE)
    return m.group(1) if m else None


def stage_full(stage, venv_dir, python_dir, models_dir, model_set):
    '''把 .venv / python / 模型仓库复制进 stage;返回 (复制文件数, 合计字节)。'''
    repos = NF4_REPOS if model_set == 'nf4' else BF16_REPOS
    count, size = 0, 0

    # 全量包对外承诺 cu128(40/50 系通用、驱动 >=572.16);用别的 CUDA 构建会让
    # README 里的驱动门槛失准,所以显式提醒而不是静默打包。
    cuda = venv_torch_cuda(venv_dir)
    if cuda and cuda != '12.8':
        print(f'警告: 该 venv 的 torch 是 CUDA {cuda},而全量包按 cu128 撰写文档'
              f'(驱动 >=572.16)。请用 install_env.bat --cuda 128 重装环境,或同步更新文档。',
              file=sys.stderr)

    def copy_dir(src, dest, label):
        nonlocal count, size
        if not src.is_dir():
            print(f'错误: {label} 不存在: {src}', file=sys.stderr)
            sys.exit(1)
        for path in sorted(src.rglob('*')):
            if any(part in EXCLUDE_DIR_PARTS or part.endswith('.pyc') for part in path.parts):
                continue
            if path.is_dir():
                continue
            rel = path.relative_to(src)
            dest_file = dest / rel
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest_file)
            count += 1
            size += path.stat().st_size

    copy_dir(venv_dir, stage / '.venv', 'venv 目录')
    copy_dir(python_dir, stage / 'python', '独立 CPython 目录')
    for repo in repos:
        src = models_dir / repo
        if not src.is_dir():
            print(f'错误: 模型仓库缺失: {src}', file=sys.stderr)
            sys.exit(1)
        copy_dir(src, stage / 'models' / 'SeeThrough' / repo, f'模型 {repo}')
    print(f'全量包内容: .venv + python/ + {len(repos)} 个模型仓库 '
          f'({count} 个文件, {size / 1024 ** 3:.2f} GB)')
    return count, size


def scrub_stage(stage):
    '''发行版脱敏:去掉构建机的绝对路径与无用组件。

    - .venv/pyvenv.cfg 的 home 改成占位符 .\\python(start.bat 首启再改写为绝对路径),
      避免把构建机的 uv/python 路径带进发行包;
    - 删除 .venv/Scripts 下的控制台脚本(exe 里烧死了构建机解释器绝对路径,且运行时用不到);
    - 清掉可能混入的缓存与临时文件。
    返回删除/改写的条目列表,便于打印。
    '''
    done = []
    venv = stage / '.venv'
    cfg = venv / 'pyvenv.cfg'
    if cfg.is_file() and (stage / 'python' / 'python.exe').is_file():
        lines = []
        for line in cfg.read_text(encoding='utf-8', errors='ignore').splitlines():
            if line.strip().startswith('home'):
                lines.append('home = .\\python')
            else:
                lines.append(line)
        cfg.write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
        done.append('pyvenv.cfg home -> .\\python')

    scripts = venv / 'Scripts'
    if scripts.is_dir():
        keep = {'python.exe', 'pythonw.exe'}
        for exe in sorted(scripts.glob('*.exe')):
            if exe.name.lower() not in keep:
                exe.unlink()
                done.append(f'删除 {exe.relative_to(stage).as_posix()}')
        # 激活/停用脚本里同样写死了构建机的 .venv 路径;全量包用 start.bat 启动,不需要它们
        for act in sorted(scripts.iterdir()):
            low = act.name.lower()
            if act.is_file() and (low.startswith('activate') or low.startswith('deactivate')):
                act.unlink()
                done.append(f'删除 {act.relative_to(stage).as_posix()}')

    junk_names = {'uv_download.zip', 'uv.zip'}
    for path in sorted(stage.rglob('*')):
        if path.is_dir() and path.name in ('__pycache__', '.pytest_cache'):
            shutil.rmtree(path, ignore_errors=True)
            done.append(f'删除目录 {path.relative_to(stage).as_posix()}')
        elif path.is_file():
            if path.suffix == '.pyc' or path.name in junk_names or path.name.startswith('_cu_tmp'):
                path.unlink()
                done.append(f'删除 {path.relative_to(stage).as_posix()}')
    return done


# 构建机特征串:出现在发行包里就说明脱敏没做干净。
# 这里用拼接构造,避免本文件自身包含完整特征串而被自己的扫描命中。
_USER = 'Administrator'
LOCAL_MARKERS = (
    ('C:\\Users\\' + _USER).encode(), ('C:/Users/' + _USER).encode(),
    ('D' + ':\\uv').encode(), ('D' + ':/uv').encode(),
    ('E' + ':\\code').encode(), ('E' + ':/code').encode(),
)

# 官方第三方二进制:内部烧录的是发布方构建机的路径,与我们的配置无关,不参与检查
CLEAN_EXEMPT = ('.venv/Scripts/python.exe', '.venv/Scripts/pythonw.exe', 'uv.exe')
CLEAN_EXEMPT_PREFIXES = ('python/',)


def verify_clean(stage):
    '''流式扫描 stage,确认没有残留构建机绝对路径;返回 [(相对路径, 命中串)]。'''
    hits = []
    chunk = 4 << 20
    for path in stage.rglob('*'):
        if not path.is_file():
            continue
        rel = path.relative_to(stage).as_posix()
        if rel in CLEAN_EXEMPT or rel.startswith(CLEAN_EXEMPT_PREFIXES):
            continue
        try:
            with open(path, 'rb') as f:
                prev, found = b'', None
                while found is None:
                    block = f.read(chunk)
                    if not block:
                        break
                    window = prev + block
                    for marker in LOCAL_MARKERS:
                        if marker in window:
                            found = marker
                            break
                    prev = block[-64:]
            if found is not None:
                hits.append((rel, found.decode('utf-8', 'replace')))
        except OSError:
            continue
    return hits


def emit_split(dist, stage, stamp, model_set, top, max_part_bytes):
    '''把 stage 拆成 4 个独立 zip + SHA256SUMS.txt + 安装脚本;返回 [(zip 路径, sha256)]。

    分卷各自是合法 zip(路径互斥,手动逐个解压到同一目录也可);安装脚本先按
    SHA256SUMS.txt 校验每个分卷(损坏时只需重传对应分卷),再依次解压。
    任一卷超过 max_part_bytes 直接中止。'''
    buckets = split_buckets(model_set)
    bad = check_split_coverage(stage, buckets)
    if bad:
        print('错误: 以下文件不落在任何分卷(或被多个分卷覆盖),请更新 split_buckets:',
              file=sys.stderr)
        for rel in bad[:20]:
            print(f'  {rel}', file=sys.stderr)
        sys.exit(1)
    name = f'see-through-fast-full-{stamp}'
    entries = []
    for label, desc, match in buckets:
        zip_path = dist / f'{name}.{label}.zip'
        print(f'打包 {label}: {desc}')
        write_zip(zip_path, stage, top, rel_filter=match)
        size = zip_path.stat().st_size
        if size > max_part_bytes:
            print(f'错误: {zip_path.name} 为 {size / 1000 ** 3:.2f} GB,超过单卷上限 '
                  f'{max_part_bytes / 1000 ** 3:.2f} GB。请调整 split_buckets 分桶规则后重试。',
                  file=sys.stderr)
            sys.exit(1)
        digest = sha256(zip_path)
        entries.append((zip_path, digest))
        print(f'  {zip_path.name}  {size / 1024 ** 3:.2f} GiB  SHA-256: {digest}')
    write_sha256_sums(dist / SUMS_NAME, entries)
    (dist / INSTALL_BAT_NAME).write_bytes(INSTALL_BAT_CONTENT.encode('ascii'))
    (dist / INSTALL_PS1_NAME).write_text(INSTALL_PS1_CONTENT, encoding='utf-8-sig',
                                         newline='\r\n')
    return entries


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--no-zip', action='store_true', help='只生成 stage 目录')
    ap.add_argument('--full', action='store_true',
                    help='全量包: 附 .venv(cu128 环境)+ 独立 CPython + NF4 模型对,开箱即用')
    ap.add_argument('--venv', type=Path, default=None,
                    help='全量包: 已装好 cu128 环境的 .venv 目录(默认仓库根 .venv)')
    ap.add_argument('--python', dest='python_dir', type=Path, default=None,
                    help='全量包: 独立 CPython 3.12 安装目录(默认自动探测 uv 托管版本)')
    ap.add_argument('--models', type=Path, default=None,
                    help='全量包: 模型根目录(默认仓库 models/SeeThrough)')
    ap.add_argument('--model-set', choices=('nf4', 'bf16'), default='nf4',
                    help='全量包: 携带哪一对模型(默认 nf4)')
    ap.add_argument('--split', action='store_true',
                    help='全量包: 拆成 4 个独立分卷 zip(附安装脚本与 SHA256SUMS),便于分卷上传')
    ap.add_argument('--max-part-gb', type=float, default=4.0,
                    help='--split: 单卷体积上限(十进制 GB,默认 4.0;超过即中止)')
    args = ap.parse_args(argv)

    dist = ROOT / 'dist'
    stage = dist / ('stage-full' if args.full else 'stage')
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
    if not (stage / '快速开始.md').is_file():
        print('警告: 包内缺少 快速开始.md(快速开始说明)', file=sys.stderr)

    total = sum(p.stat().st_size for p in stage.rglob('*') if p.is_file())
    if args.full:
        venv_dir = args.venv or (ROOT / '.venv')
        python_dir = args.python_dir or venv_home(venv_dir) or find_uv_python312()
        if python_dir is None or not python_dir.is_dir():
            print('错误: 未找到与 venv 匹配的独立 CPython 目录(uv 托管)。'
                  '用 uv 装好 3.12 或显式 --python 指定。', file=sys.stderr)
            return 1
        models_dir = args.models or (ROOT / 'models' / 'SeeThrough')
        extra, extra_size = stage_full(stage, venv_dir, python_dir, models_dir, args.model_set)
        total += extra_size
        print(f'全量包 stage 合计: {total / 1024 ** 3:.2f} GB')

    # 发行前脱敏:去掉构建机绝对路径与无用组件,并复核
    for item in scrub_stage(stage):
        print(f'  脱敏: {item}')
    hits = verify_clean(stage)
    if hits:
        print('错误: 发行包仍含本机路径,已中止:', file=sys.stderr)
        for rel, marker in hits[:20]:
            print(f'  {rel}  <- {marker}', file=sys.stderr)
        return 1
    print('脱敏检查通过: 未发现构建机绝对路径')

    if args.no_zip:
        print(f'stage 目录: {stage}  ({files} 个源码文件,合计 {total / 1024 ** 2:.1f} MB)')
        return 0

    stamp = datetime.now().strftime('%Y%m%d')
    name = 'see-through-fast-full' if args.full else 'see-through-fast-bundle'
    top = 'see-through-fast'
    if args.split:
        if not args.full:
            print('错误: --split 仅用于全量包(轻量包本身只有 ~20 MB)。', file=sys.stderr)
            return 1
        entries = emit_split(dist, stage, stamp, args.model_set, top,
                             max_part_bytes=int(args.max_part_gb * 1000 ** 3))
        print('')
        print('分卷产物(dist/,这些文件一起上传):')
        for zip_path, _digest in entries:
            print(f'  {zip_path.name}  {zip_path.stat().st_size / 1000 ** 3:.2f} GB')
        print(f'  {SUMS_NAME} / {INSTALL_BAT_NAME} / {INSTALL_PS1_NAME}')
        print('收件方把全部文件放同一目录,双击 install_parts.bat 自动校验并解压。')
        return 0
    zip_path = dist / f'{name}-{stamp}.zip'
    write_zip(zip_path, stage, top)
    size = zip_path.stat().st_size
    unit = 'GB' if size >= 1024 ** 3 else 'MB'
    scale = size / (1024 ** 3 if unit == 'GB' else 1024 ** 2)
    print(f'{"全量包" if args.full else "一键包"}: {zip_path}')
    print(f'体积: {scale:.1f} {unit}  ·  SHA-256: {sha256(zip_path)}')
    print(f'内容: uv.exe({uv.stat().st_size / 1024 ** 2:.1f} MB)+ {files} 个源码文件'
          + (f' + .venv/python/{args.model_set} 模型(未压缩合计 {total / 1024 ** 3:.2f} GB)'
             if args.full else f'(未压缩 {total / 1024 ** 2:.1f} MB)'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
