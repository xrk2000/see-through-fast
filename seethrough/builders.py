import torch
from .config import validate_low_vram_options
from .runtime.placement import configure_pipeline, prepare_phase, pipe_modules as _pipe_modules

def build_layerdiff(repo_dir, nf4=False, group_offload=False, offload_blocks=1,
                    compile_unet=False, component_offload=True, activation_chunk_size=1024,
                    low_vram=False, vae_on_cpu=False, frame_microbatch=False):
    validate_low_vram_options(low_vram, vae_on_cpu, frame_microbatch=frame_microbatch,
                              compile_unet=compile_unet,
                              group_offload=group_offload, component_offload=component_offload)
    from diffusers import DPMSolverMultistepScheduler
    from modules.layerdiffuse.vae import TransparentVAE
    from modules.layerdiffuse.layerdiff3d import UNetFrameConditionModel
    from modules.layerdiffuse.diffusers_kdiffusion_sdxl import KDiffusionStableDiffusionXLPipeline

    trans_vae = TransparentVAE.from_pretrained(repo_dir, subfolder='trans_vae', torch_dtype=torch.bfloat16)
    unet = UNetFrameConditionModel.from_pretrained(repo_dir, subfolder='unet', torch_dtype=torch.bfloat16)
    scheduler = DPMSolverMultistepScheduler.from_pretrained(repo_dir, subfolder='scheduler')
    pipe = KDiffusionStableDiffusionXLPipeline.from_pretrained(
        repo_dir, trans_vae=trans_vae, unet=unet, scheduler=scheduler, torch_dtype=torch.bfloat16)
    # Encode once before bringing VAE weights onto the GPU.
    for name in ('text_encoder', 'text_encoder_2'):
        getattr(pipe, name).to('cuda')
    with torch.no_grad():
        pipe.cache_tag_embeds()
    configure_pipeline(pipe, activation_chunk_size, component_offload, compile_unet, group_offload,
                       low_vram=low_vram, vae_on_cpu=vae_on_cpu, frame_microbatch=frame_microbatch)
    if compile_unet:
        pipe.unet.forward = torch.compile(pipe.unet.forward)
    if group_offload:
        for _, module in _pipe_modules(pipe):
            module.to('cuda')
        pipe.enable_group_offload('cuda', num_blocks_per_group=offload_blocks)
    elif component_offload and not compile_unet:
        prepare_phase(pipe, 'encode')
    return pipe


def build_marigold(repo_dir, nf4=False, group_offload=False, offload_blocks=1,
                   compile_unet=False, component_offload=True, activation_chunk_size=1024):
    from modules.marigold import MarigoldDepthPipeline
    from modules.layerdiffuse.layerdiff3d import UNetFrameConditionModel
    unet = UNetFrameConditionModel.from_pretrained(repo_dir, subfolder='unet', torch_dtype=torch.bfloat16)
    pipe = MarigoldDepthPipeline.from_pretrained(repo_dir, unet=unet, torch_dtype=torch.bfloat16)
    pipe.text_encoder.to('cuda')
    with torch.no_grad():
        pipe.cache_tag_embeds(unload_textencoders=True)
    # 深度 VAE 留在 GPU:CPU float32 编解码的耗时代价(~10x)远超显存收益;
    # 边界回收 + 去噪分帧组已把深度峰值压到预算内
    configure_pipeline(pipe, activation_chunk_size, component_offload, compile_unet, group_offload)
    if compile_unet:
        pipe.unet.forward = torch.compile(pipe.unet.forward)
    if group_offload:
        for _, module in _pipe_modules(pipe):
            module.to('cuda')
        pipe.enable_group_offload('cuda', num_blocks_per_group=offload_blocks)
    elif component_offload and not compile_unet:
        prepare_phase(pipe, 'encode')
    return pipe


