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
        if not osp.isdir(local):
            _download_repo(local, name, source)
        out.append(local)
    return tuple(out)

