import json
import os
import os.path as osp
from pathlib import Path
import logging
logger = logging.getLogger("seethrough.models")
_PRJ_ROOT = str(Path(__file__).resolve().parents[1])

MODEL_DIR_ENV = 'SEETHROUGH_MODEL_DIR'


MODEL_SOURCE_ENV = 'SEETHROUGH_MODEL_SOURCE'


MODEL_SOURCES = ('auto', 'hf', 'modelscope')


REPO_IDS = {
    'hf': {
        'seethroughv0.0.2_layerdiff3d': 'layerdifforg/seethroughv0.0.2_layerdiff3d',
        'seethroughv0.0.1_marigold': '24yearsold/seethroughv0.0.1_marigold',
        'seethroughv0.0.2_layerdiff3d_nf4': '24yearsold/seethroughv0.0.2_layerdiff3d_nf4',
        'seethroughv0.0.1_marigold_nf4': '24yearsold/seethroughv0.0.1_marigold_nf4',
    },
    'modelscope': {
        'seethroughv0.0.2_layerdiff3d': 'ljsabc/seethroughv0.0.2_layerdiff3d',
        'seethroughv0.0.1_marigold': 'ljsabc/seethroughv0.0.1_marigold',
        'seethroughv0.0.2_layerdiff3d_nf4': 'ljsabc/seethroughv0.0.2_layerdiff3d_nf4',
        'seethroughv0.0.1_marigold_nf4': 'ljsabc/seethroughv0.0.1_marigold_nf4',
    },
}


def resolve_model_source(explicit=None):
    '''返回模型源(auto/hf/modelscope);非法值直接抛错'''
    val = explicit or os.environ.get(MODEL_SOURCE_ENV) or 'auto'
    if val not in MODEL_SOURCES:
        raise ValueError(f'未知模型源 {val!r},可选 {"/".join(MODEL_SOURCES)}')
    return val


def resolve_model_dir(explicit=None):
    '''返回 (model_dir, 来源说明)'''
    if explicit:
        return explicit, '--model_dir 参数'
    env = os.environ.get(MODEL_DIR_ENV)
    if env:
        return env, f'环境变量 {MODEL_DIR_ENV}'
    return osp.join(_PRJ_ROOT, 'models', 'SeeThrough'), '项目内默认 models/SeeThrough'


REPO_MANIFEST_PATH = Path(__file__).with_name('repo_manifests.json')
_REPO_MANIFESTS = None


def _load_repo_manifests():
    '''文件尺寸清单(仓库 -> {相对路径: 字节数});加载失败视为无清单,退回旧行为。'''
    global _REPO_MANIFESTS
    if _REPO_MANIFESTS is None:
        try:
            data = json.loads(REPO_MANIFEST_PATH.read_text(encoding='utf-8'))
            _REPO_MANIFESTS = {k: v for k, v in data.items()
                               if not k.startswith('_') and isinstance(v, dict)}
        except (OSError, ValueError):
            logger.warning('[models] 尺寸清单缺失或损坏,完整性检查退回非空判断')
            _REPO_MANIFESTS = {}
    return _REPO_MANIFESTS


def repo_status(repo_dir, name):
    '''模型仓库完整性。返回 (状态, 不符文件列表):
    'ok' 完整 / 'missing' 目录不存在 / 'incomplete' 清单内文件缺失或大小不符 /
    'unknown' 无该仓库清单(调用方退回"目录非空"判断)。
    只校验清单内的文件,目录里多出的文件不视为问题。'''
    d = Path(repo_dir)
    manifest = _load_repo_manifests().get(name)
    if manifest is None:
        return 'unknown', []
    if not d.is_dir():
        return 'missing', []
    bad = [rel for rel, size in manifest.items()
           if not (d / rel).is_file() or (d / rel).stat().st_size != size]
    return ('incomplete', bad) if bad else ('ok', [])


def repo_available(repo_dir, name):
    '''轻量可用性判断(WebUI 展示用):完整,或无清单且目录非空。'''
    status, _ = repo_status(repo_dir, name)
    if status == 'ok':
        return True
    if status == 'unknown':
        d = Path(repo_dir)
        return d.is_dir() and any(d.iterdir())
    return False


def prune_mismatched(repo_dir, name):
    '''删除与清单大小不符的本地文件(续传前清理,避免坏文件留驻),返回已删相对路径。'''
    status, bad = repo_status(repo_dir, name)
    removed = []
    if status == 'incomplete':
        d = Path(repo_dir)
        for rel in bad:
            p = d / rel
            if p.is_file():
                try:
                    p.unlink()
                    removed.append(rel)
                except OSError as e:
                    logger.warning(f'[models] 无法删除损坏文件 {p}: {e}')
    return removed


def _download_hf(local_dir, repo_id):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id, local_dir=local_dir)


def _download_modelscope(local_dir, repo_id):
    try:
        from modelscope import snapshot_download
    except ImportError as e:
        raise RuntimeError('未安装 modelscope 包:pip install modelscope') from e
    return snapshot_download(repo_id, local_dir=local_dir)


def _download_repo(local_dir, name, source):
    '''按源下载一个仓库到 local_dir;auto = HF 失败换 ModelScope 兜底'''
    removed = prune_mismatched(local_dir, name)
    if removed:
        logger.info(f'[models] 仓库 {name} 有 {len(removed)} 个文件大小不符,已清除待重新下载'
                    f'(如 {removed[:3]})')
    errors = []
    order = ('modelscope',) if source == 'modelscope' else ('hf', 'modelscope')
    for src in order:
        repo_id = REPO_IDS[src][name]
        try:
            logger.info(f'[models] 本地缺失,从 {"HuggingFace" if src == "hf" else "ModelScope"} 下载 {repo_id} -> {local_dir}')
            if src == 'hf':
                logger.info('[models] 提示:HF 通道可用环境变量 HF_ENDPOINT=https://hf-mirror.com 镜像加速')
            (_download_hf if src == 'hf' else _download_modelscope)(local_dir, repo_id)
            return local_dir, src
        except Exception as e:
            errors.append(f'{src}({repo_id}): {e}')
            if source == 'auto' and src == 'hf':
                logger.info(f'[models] HF 下载失败,尝试 ModelScope 兜底')
    raise FileNotFoundError(
        '模型下载失败:\n  ' + '\n  '.join(errors) +
        f'\n可手动下载仓库放到 {local_dir},或设置环境变量 {MODEL_DIR_ENV} 指向已有模型目录')


def resolve_repo_dirs(model_dir, nf4, layerdiff_dir=None, depth_dir=None, model_source=None):
    source = resolve_model_source(model_source)
    names = (('seethroughv0.0.2_layerdiff3d_nf4', 'seethroughv0.0.1_marigold_nf4') if nf4
             else ('seethroughv0.0.2_layerdiff3d', 'seethroughv0.0.1_marigold'))
    out = []
    for override, name in zip((layerdiff_dir, depth_dir), names):
        if override:
            out.append(override)
            continue
        local = osp.join(model_dir, name)
        status, _ = repo_status(local, name)
        if status == 'incomplete':
            logger.info(f'[models] 本地仓库不完整,续传补齐 {name} -> {local}')
            _download_repo(local, name, source)
        elif status == 'missing':
            _download_repo(local, name, source)
        elif status == 'unknown' and not (osp.isdir(local) and any(Path(local).iterdir())):
            _download_repo(local, name, source)
        out.append(local)
    return tuple(out)

