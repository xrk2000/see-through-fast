"""Compatibility facade for historical scripts; application modules use explicit engines."""
from importlib import import_module
_DEFAULT_ENGINE = None


def get_default_engine():
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        from .engine import InferenceEngine
        _DEFAULT_ENGINE = InferenceEngine()
    return _DEFAULT_ENGINE


def reset_pipelines():
    get_default_engine().reset()


def offload(name):
    get_default_engine().offload(name)


def ensure_on_gpu(name):
    get_default_engine().ensure_on_gpu(name)


def build_layerdiff(repo_dir, nf4=False, group_offload=False, offload_blocks=1,
                    compile_unet=False, component_offload=True, activation_chunk_size=1024,
                    low_vram=False, vae_on_cpu=False, frame_microbatch=False):
    return get_default_engine().build_layerdiff(**locals())

def build_marigold(repo_dir, nf4=False, group_offload=False, offload_blocks=1,
                   compile_unet=False, component_offload=True, activation_chunk_size=1024):
    return get_default_engine().build_marigold(**locals())

def run_single_staged(srcp, out_dir, *, nf4, resolution, resolution_depth, steps,
                      depth_steps, seed, export_size=None, tblr_split=False, decode_batch=1, attention='auto',
                      group_offload=False, group_offload_blocks=1, compile=False,
                      no_stage_offload=False, low_vram=False, vae_on_cpu=False, frame_microbatch=False, model_dir=None,
                      layerdiff_dir=None, depth_dir=None, save_to_psd=True, progress_cb=None,
                      model_source=None, activation_chunk_size=1024, vram_trace=False, vram_limit_gb=None,
                      disable_progressbar=False, save_intermediate_images=False, _memory_trace=None):
    return get_default_engine().run_single_staged(**locals())

EXPORTS = {'resolve_model_source': 'seethrough.model_store', 'resolve_model_dir': 'seethrough.model_store', 'resolve_repo_dirs': 'seethrough.model_store', 'MODEL_SOURCES': 'seethrough.model_store', 'MODEL_DIR_ENV': 'seethrough.model_store', 'MODEL_SOURCE_ENV': 'seethrough.model_store', 'REPO_IDS': 'seethrough.model_store', 'run_layerdiff': 'seethrough.stages.layerdiff', 'run_depth': 'seethrough.stages.depth', 'collect_parts': 'seethrough.stages.extract', 'label_lr_split': 'seethrough.stages.extract', 'process_cuts': 'seethrough.stages.extract', 'part_lr_split': 'seethrough.stages.extract', 'tag_lr_split': 'seethrough.stages.extract', 'save_part_inmem': 'seethrough.stages.extract', 'further_extract': 'seethrough.stages.extract', 'dump_psd_outputs': 'seethrough.exporting.psd', 'save_intermediates': 'seethrough.exporting.psd', 'export_resize': 'seethrough.exporting.psd', 'apply_attention_backend': 'seethrough.runtime.attention', '_unsupported_attention': 'seethrough.runtime.attention', 'nf4_supported': 'seethrough.runtime.hardware', 'recommend_config': 'seethrough.runtime.hardware', 'VALID_BODY_PARTS_V2': 'seethrough.stages.tags', 'BODY_TAG_LIST': 'seethrough.stages.tags', 'HEAD_TAG_LIST': 'seethrough.stages.tags', 'COMPOSE_LIST': 'seethrough.stages.tags', 'main': 'seethrough.cli', 'parse_args': 'seethrough.cli'}

def __getattr__(name):
    if name in ('_pipes', '_pipe_config'):
        return getattr(get_default_engine(), name)
    if name == '_last_memory':
        return get_default_engine().last_memory
    if name in EXPORTS:
        return getattr(import_module(EXPORTS[name]), name)
    raise AttributeError(name)
