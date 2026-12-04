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


def download_cugan(target, url=None):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    urls = [url] if url else cugan_urls()
    context = ssl.create_default_context()
    try:
        import certifi
    except ImportError:
        pass  # The system trust store is still available.
    else:
        context.load_verify_locations(cafile=certifi.where())

    for source in urls:
        tmp = None
        print(f'  下载 Real-CUGAN 超分权重 -> {target} ({source})')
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
                if not done or (total and done != total) or digest.hexdigest() != CUGAN_SHA256:
                    raise ValueError('Real-CUGAN 权重不完整或 SHA-256 与官方文件不符')
            tmp.replace(target)
            return
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError,
                ValueError, OSError) as exc:
            if source == urls[-1]:
                print(f'  提示: 也可用浏览器手动下载,核对 SHA-256 {CUGAN_SHA256} 后放到 {target}。'
                      f'官方仓库: https://github.com/bilibili/ailab/tree/main/Real-CUGAN', file=sys.stderr)
                raise
            print(f'  镜像下载失败({exc}),尝试下一个源。', file=sys.stderr)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)