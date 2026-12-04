import os
import os.path as osp
import gc
import time
import logging
import numpy as np
import torch
from PIL import Image
from .config import InferenceConfig, validate_low_vram_options
from .events import ProgressEvent
from .model_store import resolve_model_dir, resolve_repo_dirs
from .stages.layerdiff import run_layerdiff
from .stages.depth import run_depth
from .stages.extract import further_extract
from .exporting.psd import export_resize, dump_psd_outputs, save_intermediates
from .runtime.memory import MemoryTrace
from .runtime.budget import configure_memory_budget
from .runtime.hardware import recommend_config, nf4_supported
from .runtime.placement import configure_pipeline, prepare_phase, pipe_modules
from .runtime.attention import apply_attention_backend
from utils.torch_utils import seed_everything
logger = logging.getLogger('seethrough.engine')

def execute(engine, srcp, out_dir, *, nf4, resolution, export_size, resolution_depth, steps,
                      depth_steps, seed, tblr_split=False, lr_split=False, hair_split=False,
                      upscaler=False,
                       decode_batch=1, attention='auto',
                      group_offload=False, group_offload_blocks=1, compile=False,
                      no_stage_offload=False, low_vram=False, vae_on_cpu=False, frame_microbatch=False, model_dir=None,
                      layerdiff_dir=None, depth_dir=None, save_to_psd=True, progress_cb=None,
                      model_source=None, activation_chunk_size=1024, vram_trace=False, vram_limit_gb=None,
                      disable_progressbar=False, save_intermediate_images=False, _memory_trace=None, on_progress=None):
    '''WebUI 分阶段单图执行(生成器):阶段完成即时产出中间结果。

    依次 yield:
      ('stage1-start', None)                        进入阶段 1(加载/构建 LayerDiff)
      ('stage1', {'layers', 'fullpage'})            图层已生成(已缩放到导出画布)
      ('stage2-start', None)                        进入阶段 2(构建 Marigold)
      ('stage2', {'depths', 'depth_meta'})          深度已生成
      ('stage3-start', None)                        进入阶段 3(拆分 + PSD 导出)
      ('stage3', {'psd', 'parts', 'total', 'hair', 'zparts'})   全部完成
        hair: hair_split 或 tblr_split 开启时为 [{'tag':'hairb'|'hairf', 'img', 'xyxy'}],否则 None
        zparts: 按最终 z 序(远→近)排列的部件列表 [{'tag','img','dimg','median','xyxy'}]
    progress_cb(pct, note): 阶段 3 子步骤进度回调(pct 为整体百分比 72-91),可选。
    生成器帧持有中间数组,迭代结束后自动释放;CLI 和 WebUI 共用本执行路径。
    '''
    validate_low_vram_options(low_vram, vae_on_cpu, frame_microbatch=frame_microbatch, compile_unet=compile,
                              group_offload=group_offload, component_offload=not no_stage_offload,
                              decode_batch=decode_batch, attention=attention)
    trace = _memory_trace
    budget = trace.configuration.get('budget')
    model_dir, msrc = resolve_model_dir(model_dir)
    logger.info(f'[models] 模型目录: {model_dir}({msrc})')
    repo_ld, repo_md = resolve_repo_dirs(model_dir, nf4, layerdiff_dir, depth_dir, model_source)
    for p in (repo_ld, repo_md):
        if not osp.isdir(p):
            raise FileNotFoundError(f'model repo not found: {p}')

    stage_offload = (not no_stage_offload) and (not group_offload) and (not compile)
    trace.configuration.update(component_offload=stage_offload,
                               activation_chunk_size=0 if compile else activation_chunk_size)
    config_key = (osp.abspath(repo_ld), osp.abspath(repo_md), nf4, group_offload,
                  group_offload_blocks, compile, stage_offload, low_vram, vae_on_cpu, frame_microbatch)
    engine.prepare_cache(config_key)
    if compile and activation_chunk_size:
        logger.info('[memory] torch.compile: activation chunking disabled')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(out_dir, exist_ok=True)

    srcname = osp.splitext(osp.basename(srcp))[0]
    input_img = np.array(Image.open(srcp).convert('RGBA'))
    t_all = time.time()
    seed_everything(seed)

    # ---- 阶段 1:LayerDiff 图层 ----
    yield ('stage1-start', None)
    trace.begin('layerdiff_build')
    engine.ensure_on_gpu('layerdiff')
    layerdiff_options = ({'low_vram': low_vram, 'vae_on_cpu': vae_on_cpu,
                          'frame_microbatch': frame_microbatch} if low_vram or vae_on_cpu else {})
    pipe_ld = engine.build_layerdiff(repo_ld, nf4=nf4, group_offload=group_offload,
                              offload_blocks=group_offload_blocks, compile_unet=compile,
                              component_offload=stage_offload, activation_chunk_size=activation_chunk_size,
                              **layerdiff_options)
    configure_pipeline(pipe_ld, activation_chunk_size, stage_offload, compile, group_offload,
                       **layerdiff_options)
    pipe_ld.memory_trace = trace
    pipe_ld.step_callback = (lambda substage, current, total: on_progress(ProgressEvent("layerdiff", substage, current, total))) if on_progress else None
    pipe_ld.decode_batch_size = decode_batch
    attn_stats = apply_attention_backend(attention)
    t0 = time.time()
    layers, fullpage = run_layerdiff(pipe_ld, input_img, resolution=resolution,
                                     num_inference_steps=steps, seed=seed, disable_progressbar=disable_progressbar)
    # 可选 Real-CUGAN 超分:主路径用 SR 结果,同时保留 Lanczos4 的 before 版本供查看器对比
    layers_before = fullpage_before = None
    if upscaler:
        from .sr_cugan import load_cugan, upscale_rgba_layers
        from .sr_weights import cugan_target, valid_cugan_file
        weight = cugan_target(model_dir)
        if not valid_cugan_file(weight):
            raise FileNotFoundError(
                f'Real-CUGAN 超分权重缺失或 SHA-256 校验失败: {weight}\n'
                f'请先运行 download_models.bat 选择选项 5,或 python tools/download_models.py --set sr')
        target = export_size or resolution
        t_sr = time.time()
        layers_sr, fullpage_sr = upscale_rgba_layers(layers, fullpage, target, load_cugan(weight))
        layers_before, fullpage_before = export_resize(layers, fullpage, target)
        layers, fullpage = layers_sr, fullpage_sr
        logger.info(f'[upscaler] Real-CUGAN 保守 4x, {time.time() - t_sr:.1f}s')
    else:
        layers, fullpage = export_resize(layers, fullpage, export_size)
    logger.info(f'[layerdiff] {len(layers)} layers, {time.time() - t0:.1f}s')
    if stage_offload:
        engine.offload('layerdiff')
    yield ('stage1', {'layers': layers, 'fullpage': fullpage})

    # ---- 阶段 2:Marigold 深度 ----
    yield ('stage2-start', None)
    trace.begin('depth_build')
    engine.ensure_on_gpu('marigold')
    pipe_md = engine.build_marigold(repo_md, nf4=nf4, group_offload=False,
                              offload_blocks=group_offload_blocks, compile_unet=compile,
                             component_offload=stage_offload, activation_chunk_size=activation_chunk_size)
    # 深度 VAE 留在 GPU:CPU float32 编解码的耗时代价(~10x)远超显存收益,
    # 边界回收 + 去噪分帧组已把深度峰值压到预算内
    configure_pipeline(pipe_md, activation_chunk_size, stage_offload, compile, False)
    # 深度去噪按帧组切分(帧即 UNet batch 维,输出与整批一致);低显存默认 8 帧/组
    pipe_md.denoise_chunk = 8 if low_vram else 0
    pipe_md.memory_trace = trace
    pipe_md.step_callback = (lambda substage, current, total: on_progress(ProgressEvent("depth", "depth", current, total))) if on_progress else None
    t0 = time.time()
    depths, depth_meta, blended = run_depth(pipe_md, layers, fullpage, resolution=resolution_depth,
                                            num_inference_steps=depth_steps, seed=seed,
                                            disable_progressbar=disable_progressbar, return_blend=save_intermediate_images)
    logger.info(f'[marigold] {len(depths)} depth maps, {time.time() - t0:.1f}s')
    # before 版本的深度要在 marigold 卸载前跑(复用同一 pipe,约 +17s)
    depths_before = depth_meta_before = None
    if upscaler:
        depths_before, depth_meta_before, _ = run_depth(
            pipe_md, layers_before, fullpage_before, resolution=resolution_depth,
            num_inference_steps=depth_steps, seed=seed, disable_progressbar=True, return_blend=False)
    if stage_offload:
        engine.offload('marigold')
    yield ('stage2', {'depths': depths, 'depth_meta': depth_meta})

    # ---- 阶段 3:部件拆分 + PSD 导出 ----
    yield ('stage3-start', None)
    trace.begin('extract_export')
    if save_intermediate_images:
        save_intermediates(osp.join(out_dir, srcname), layers, depths, depth_meta, fullpage, blended)
    t0 = time.time()
    # tblr_split 为兼容开关,等价同时开启左右拆分与头发前后拆分
    tag2pinfo = further_extract(layers, depths, depth_meta, fullpage,
                                lr_split=lr_split or tblr_split,
                                hair_split=hair_split or tblr_split,
                                progress_cb=progress_cb)
    logger.info(f'[extract] {len(tag2pinfo)} parts, {time.time() - t0:.1f}s')
    # before(Lanczos4)部件集:供查看器 SR 对比;不写 PSD
    zparts_nosr = None
    if upscaler:
        tag2pinfo_nosr = further_extract(layers_before, depths_before, depth_meta_before, fullpage_before,
                                         lr_split=lr_split or tblr_split,
                                         hair_split=hair_split or tblr_split,
                                         progress_cb=None)
        zparts_nosr = [{'tag': pd['tag'], 'img': pd['img'], 'xyxy': [int(v) for v in pd['xyxy']],
                        'median': float(pd['depth_median'])}
                       for pd in sorted(tag2pinfo_nosr.values(), key=lambda x: x['depth_median'], reverse=True)]
        del layers_before, fullpage_before, depths_before
        logger.info(f'[upscaler] before parts, {len(zparts_nosr)}')

    # 头发前后拆分件(dump 会剥离 img,先持有引用)
    hair = None
    hp, hb = tag2pinfo.get('hairf'), tag2pinfo.get('hairb')
    if hp and hb and 'img' in hp and 'img' in hb:
        hair = [{'tag': 'hairb(后发)', 'img': hb['img'], 'xyxy': [int(v) for v in hb['xyxy']]},
                {'tag': 'hairf(前发)', 'img': hp['img'], 'xyxy': [int(v) for v in hp['xyxy']]}]

    # 最终 z 序部件(远→近,与 dump_psd_outputs 的排序一致;dimg=部件自身深度裁剪)
    zparts = [{'tag': pd['tag'], 'img': pd['img'], 'dimg': pd['depth'],
               'median': float(pd['depth_median']), 'xyxy': [int(v) for v in pd['xyxy']]}
              for pd in sorted(tag2pinfo.values(), key=lambda x: x['depth_median'], reverse=True)]

    psd_savep = None
    if save_to_psd:
        psd_savep = osp.join(out_dir, srcname + '.psd')
        dump_psd_outputs(tag2pinfo, fullpage.shape[:2], psd_savep)
        logger.info(f'[psd] {psd_savep}')
    if attn_stats['used'] or attn_stats['fallback']:
        logger.info(f"[attn] {attn_stats['backend']}: used={attn_stats['used']} fallback={attn_stats['fallback']}")
    logger.info(f'[done] {srcname} total {time.time() - t_all:.1f}s')
    trace.mark('complete')
    trace.configuration = {'resolution': resolution, 'nf4': nf4, 'attention': attn_stats,
                           'low_vram': low_vram, 'vae_on_cpu': vae_on_cpu, 'frame_microbatch': frame_microbatch,
                           'seed': seed, 'steps': steps, 'depth_steps': depth_steps,
                           'resolution_depth': resolution_depth,
                           'activation_chunk_size': 0 if compile else activation_chunk_size,
                           'component_offload': stage_offload,
                           'vram_limit_gb': vram_limit_gb, 'budget': budget}
    memory = trace.report()
    logger.info(f'[vram] peak allocated this image: {trace.peak_allocated / 2**30:.2f} GiB')
    yield ('stage3', {'psd': psd_savep, 'parts': len(tag2pinfo), 'total': time.time() - t_all,
                      'hair': hair, 'zparts': zparts, 'memory': memory, 'zparts_nosr': zparts_nosr})



class Backend:
    """Real tensor/image operations, separated from the standard-library engine."""
    @staticmethod
    def make_trace(enabled):
        return MemoryTrace(enabled)

    @staticmethod
    def resolve(config, trace):
        trace.configuration = config.as_dict()
        budget = configure_memory_budget(config.vram_limit_gb)
        trace.configuration['budget'] = budget
        resolved = config.resolve(recommend_config, nf4_supported)
        for notice in resolved.notices:
            logger.warning(notice)
        trace.configuration.update(resolved.config.as_dict())
        trace.configuration['budget'] = budget
        return resolved

    @staticmethod
    def build_layerdiff(*args, **kwargs):
        from .builders import build_layerdiff
        return build_layerdiff(*args, **kwargs)

    @staticmethod
    def build_marigold(*args, **kwargs):
        from .builders import build_marigold
        return build_marigold(*args, **kwargs)

    execute = staticmethod(execute)

    @staticmethod
    def cleanup_memory():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def offload(pipe):
        if pipe is None:
            return
        for _, module in pipe_modules(pipe):
            module.to('cpu')
        Backend.cleanup_memory()

    @staticmethod
    def ensure_on_gpu(pipe):
        if pipe is None or getattr(pipe, 'component_offload', False) or getattr(pipe, 'uses_group_offload', False):
            return
        for _, module in pipe_modules(pipe):
            module.to('cuda')

    @staticmethod
    def restore_attention():
        apply_attention_backend('auto')

    @staticmethod
    def diagnose_error(error):
        if isinstance(error, torch.OutOfMemoryError):
            logger.error(torch.cuda.memory_summary(abbreviated=True))
