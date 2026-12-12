"""LaMa weight sources, verified download, and storage layout (model_dir/lama/)."""
import hashlib
import http.client
import os
from pathlib import Path
import ssl
import sys
import tempfile
import urllib.error
import urllib.request

LAMA_FILE = 'lama_large_512px.ckpt'
LAMA_DEFAULT_URL = 'https://modelscope.cn/models/bagezifu/lama-anime-manga-inpainting/resolve/master/' + LAMA_FILE
LAMA_FALLBACK_URL = 'https://hf-mirror.com/dreMaz/AnimeMangaInpainting/resolve/main/' + LAMA_FILE
# SHA-256 from the official Git LFS pointer.
LAMA_SHA256 = '11d30fbb3000fb2eceae318b75d9ced9229d99ae990a7f8b3ac35c8d31f2c935'
LAMA_URL_ENV = 'SEETHROUGH_LAMA_URL'


def lama_url():
    return os.environ.get(LAMA_URL_ENV) or LAMA_DEFAULT_URL


def lama_target(model_dir=None):
    '''LaMa 权重路径:<模型根目录>/lama/lama_large_512px.ckpt(与 realcugan/seedvr2 同级)。'''
    if model_dir is None:
        from .model_store import resolve_model_dir
        model_dir, _ = resolve_model_dir(None)
    return Path(model_dir) / 'lama' / LAMA_FILE


def lama_legacy_target():
    '''旧版位置(torch hub 缓存);仅为兼容已有安装保留,新下载一律用 lama_target。'''
    cache = Path(os.getenv('XDG_CACHE_HOME', '~/.cache')) / 'torch'
    home = Path(os.getenv('TORCH_HOME', cache)).expanduser()
    return home / 'hub' / 'checkpoints' / LAMA_FILE


def find_lama_file(model_dir=None):
    '''实际可用的权重路径:新位置优先,其次旧缓存位置;都没有则返回新位置(供下载)。'''
    new = lama_target(model_dir)
    if valid_lama_file(new):
        return new
    legacy = lama_legacy_target()
    if valid_lama_file(legacy):
        return legacy
    return new


def valid_lama_file(path):
    if not path.is_file():
        return False
    digest = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest() == LAMA_SHA256


def download_lama(target, url):
    target.parent.mkdir(parents=True, exist_ok=True)
    urls = [url]
    if url == LAMA_DEFAULT_URL and not os.environ.get(LAMA_URL_ENV):
        urls.append(LAMA_FALLBACK_URL)
    context = ssl.create_default_context()
    try:
        import certifi
    except ImportError:
        pass  # The system trust store is still available.
    else:
        context.load_verify_locations(cafile=certifi.where())

    for source in urls:
        tmp = None
        print(f'  下载 LaMa 补全权重 -> {target} ({source})')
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
                            print(f'\r  进度 {done / 1048576:.0f}/{total / 1048576:.0f} MB', end='', flush=True)
                print()
                if not done or (total and done != total) or digest.hexdigest() != LAMA_SHA256:
                    raise ValueError('LaMa 权重不完整或 SHA-256 与官方文件不符')
            tmp.replace(target)
            return
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, ValueError) as exc:
            if source == urls[-1]:
                raise
            print(f'  镜像下载失败（{exc}），正在尝试 hf-mirror 备用镜像。', file=sys.stderr)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
