"""Real-CUGAN 超分权重源与校验(可选功能,默认不下载、不随包分发)。

权重版权归 bilibili(aiLAB),官方仓库未附明确开源许可,仅限个人使用;
本模块只提供下载链与完整性校验,不分发权重。代码侧架构见 sr_cugan.py(vendored, MIT)。
"""
import hashlib
import http.client
import os
import ssl
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

CUGAN_FILE = 'up4x-latest-conservative.pth'
# bilibili 官方 ModelScope 镜像(无需代理;默认源)
CUGAN_DEFAULT_URL = ('https://modelscope.cn/api/v1/models/bilibili/cv_bilibili_image-super-resolution/repo'
                     f'?Revision=master&FilePath=weights_v3/{CUGAN_FILE}')
CUGAN_FALLBACK_URLS = (
    f'https://hf-mirror.com/spaces/mayhug/Real-CUGAN/resolve/main/weights/{CUGAN_FILE}',
    f'https://huggingface.co/spaces/mayhug/Real-CUGAN/resolve/main/weights/{CUGAN_FILE}',
)
# SHA-256 与文件大小来自 ModelScope 官方仓库 API(LFS 内容哈希),与 HF 镜像文件一致。
CUGAN_SHA256 = 'a8c8185def699b0883662a02df0ef2e6db3b0275170b6cc0d28089b64b273427'
CUGAN_SIZE = 5636403
CUGAN_URL_ENV = 'SEETHROUGH_CUGAN_URL'

# ---- SeedVR2-3B(可选超分,Apache-2.0)----
# 默认源 ModelScope Comfy-Org/SeedVR2(ComfyUI 生态官方镜像,无需代理);
# 回退 hf-mirror -> huggingface 同仓库路径。SHA-256/大小取自 ModelScope 仓库 API。
SEEDVR2_REPO = 'Comfy-Org/SeedVR2'
SEEDVR2_DIT_FILES = {
    'fp8': ('diffusion_models/seedvr2_3b_fp8_e4m3fn.safetensors', 3392794232,
            'a0226eaa2c3e6f47ae5ce83225120f16479da890ced1a3bc32b1a14619787914'),
    'fp16': ('diffusion_models/seedvr2_3b_fp16.safetensors', 6784268336,
             '98669fd2c06df5eca88baf68cd5c478775c8e61fc110e598c52b350145ea2660'),
}
SEEDVR2_VAE = ('vae/ema_vae_fp16.safetensors', 501324814,
               '20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1')
SEEDVR2_DIR = 'seedvr2'
# 设为仓库裸目录 URL(如 https://hf-mirror.com/Comfy-Org/SeedVR2/resolve/main)时,
# dit 与 vae 都按该前缀拼接,跳过默认链。
SEEDVR2_URL_ENV = 'SEETHROUGH_SEEDVR2_URL'


def cugan_urls():
    urls = [os.environ.get(CUGAN_URL_ENV) or CUGAN_DEFAULT_URL]
    if not os.environ.get(CUGAN_URL_ENV):
        urls.extend(CUGAN_FALLBACK_URLS)
    return urls


def cugan_target(model_dir=None):
    if model_dir is None:
        from .model_store import resolve_model_dir
        model_dir, _ = resolve_model_dir(None)
    return Path(model_dir) / 'realcugan' / CUGAN_FILE


def cugan_available(model_dir=None):
    '''轻量存在性检查(WebUI 渲染用);完整 SHA-256 校验在下载与加载时做。'''
    p = cugan_target(model_dir)
    return p.is_file() and p.stat().st_size == CUGAN_SIZE


def valid_cugan_file(path):
    p = Path(path)
    if not p.is_file():
        return False
    digest = hashlib.sha256()
    with p.open('rb') as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest() == CUGAN_SHA256


def _ssl_context():
    context = ssl.create_default_context()
    try:
        import certifi
    except ImportError:
        pass  # The system trust store is still available.
    else:
        context.load_verify_locations(cafile=certifi.where())
    return context


def _download_verified(urls, target, sha256, label, hint):
    '''逐源下载并校验 SHA-256/大小;.part 临时文件,失败自动换源。'''
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    context = _ssl_context()
    for source in urls:
        tmp = None
        print(f'  下载 {label} -> {target} ({source})')
        try:
            with urllib.request.urlopen(source, timeout=60, context=context) as response:
                total = int(response.headers.get('Content-Length') or 0)
                digest = hashlib.sha256()
                done = 0
                with tempfile.NamedTemporaryFile(dir=target.parent, suffix='.part', delete=False) as f:
                    tmp = Path(f.name)
                    while chunk := response.read(1 << 20):
                        f.write(chunk)
                        digest.update(chunk)
                        done += len(chunk)
                        if total:
                            print(f'\r  进度 {done / 1048576:.1f}/{total / 1048576:.1f} MB', end='', flush=True)
                    print()
            if not done or digest.hexdigest() != sha256:
                raise ValueError(f'{label} 权重不完整或 SHA-256 与官方文件不符')
            tmp.replace(target)
            return
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError,
                ValueError, OSError) as exc:
            if source == urls[-1]:
                print(f'  提示: {hint} 核对 SHA-256 {sha256} 后放到 {target}。', file=sys.stderr)
                raise
            print(f'  镜像下载失败({exc}),尝试下一个源。', file=sys.stderr)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)


def download_cugan(target, url=None):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    urls = [url] if url else cugan_urls()
    _download_verified(urls, target, CUGAN_SHA256, 'Real-CUGAN 超分权重',
                       '也可用浏览器手动下载。官方仓库: https://github.com/bilibili/ailab/tree/main/Real-CUGAN')


# ---------------------------- SeedVR2-3B ----------------------------

def seedvr2_urls(rel):
    base = os.environ.get(SEEDVR2_URL_ENV)
    if base:
        return [f'{base.rstrip("/")}/{rel}']
    urls = [f'https://modelscope.cn/api/v1/models/{SEEDVR2_REPO}/repo?Revision=master&FilePath={rel}']
    urls.append(f'https://hf-mirror.com/{SEEDVR2_REPO}/resolve/main/{rel}')
    urls.append(f'https://huggingface.co/{SEEDVR2_REPO}/resolve/main/{rel}')
    return urls


def _seedvr2_model_dir(model_dir=None):
    if model_dir is None:
        from .model_store import resolve_model_dir
        model_dir, _ = resolve_model_dir(None)
    return Path(model_dir) / SEEDVR2_DIR


def seedvr2_dit_target(model_dir=None, precision='fp8'):
    rel, _, _ = SEEDVR2_DIT_FILES[precision]
    return _seedvr2_model_dir(model_dir) / Path(rel).name


def seedvr2_vae_target(model_dir=None):
    return _seedvr2_model_dir(model_dir) / Path(SEEDVR2_VAE[0]).name


def seedvr2_dit_path(model_dir=None):
    '''现存 dit 文件(fp8 优先);都没有则 None。'''
    for precision in ('fp8', 'fp16'):
        rel, size, _ = SEEDVR2_DIT_FILES[precision]
        p = _seedvr2_model_dir(model_dir) / Path(rel).name
        if p.is_file() and p.stat().st_size == size:
            return p
    return None


def seedvr2_available(model_dir=None):
    '''轻量存在性检查(WebUI 渲染用);完整 SHA-256 校验在下载与加载时做。'''
    vae = seedvr2_vae_target(model_dir)
    return seedvr2_dit_path(model_dir) is not None and vae.is_file() and vae.stat().st_size == SEEDVR2_VAE[1]


def valid_seedvr2_file(path):
    p = Path(path)
    if not p.is_file():
        return False
    name = p.name
    for rel, size, sha in (SEEDVR2_DIT_FILES['fp8'], SEEDVR2_DIT_FILES['fp16'], SEEDVR2_VAE):
        if Path(rel).name == name:
            if p.stat().st_size != size:
                return False
            digest = hashlib.sha256()
            with p.open('rb') as f:
                while chunk := f.read(1 << 20):
                    digest.update(chunk)
            return digest.hexdigest() == sha
    return False


def download_seedvr2(model_dir=None, precision='fp8', include=('dit', 'vae')):
    '''下载 SeedVR2-3B dit(fp8/fp16)+ VAE;逐文件链式下载并校验。'''
    items = []
    if 'dit' in include:
        items.append((SEEDVR2_DIT_FILES[precision], f'SeedVR2-3B {precision} 超分权重'))
    if 'vae' in include:
        items.append((SEEDVR2_VAE, 'SeedVR2 VAE 权重'))
    for (rel, size, sha), label in items:
        target = _seedvr2_model_dir(model_dir) / Path(rel).name
        _download_verified(seedvr2_urls(rel), target, sha, label,
                           f'也可用浏览器手动下载(仓库 {SEEDVR2_REPO})。')