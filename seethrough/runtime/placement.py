"""Component placement for sequential inference, independent of weight precision."""
import gc

import torch
from ..config import validate_low_vram_options


def pipe_modules(pipe):
    for name in ('unet', 'vae', 'trans_vae', 'text_encoder', 'text_encoder_2'):
        module = getattr(pipe, name, None)
        if module is not None and not isinstance(module, torch.nn.Identity):
            yield name, module


def configure_pipeline(pipe, activation_chunk_size=1024, component_offload=True,
                       compile_unet=False, group_offload=False, low_vram=False, vae_on_cpu=False,
                       frame_microbatch=False):
    validate_low_vram_options(low_vram, vae_on_cpu, frame_microbatch=frame_microbatch,
                              compile_unet=compile_unet,
                              group_offload=group_offload, component_offload=component_offload)
    if activation_chunk_size < 0:
        raise ValueError('activation_chunk_size must be nonnegative')
    pipe.execution_device = torch.device('cuda')
    pipe.component_offload = component_offload and not (compile_unet or group_offload)
    pipe.uses_group_offload = group_offload
    pipe.vae_on_cpu = vae_on_cpu
    size = 0 if compile_unet else activation_chunk_size
    for module in pipe.unet.modules():
        module.low_vram = low_vram
        module.frame_microbatch = frame_microbatch
        if hasattr(module, 'activation_chunk_size'):
            module.activation_chunk_size = size
    if not pipe.component_offload and not group_offload:
        for _, module in pipe_modules(pipe):
            module.to(pipe.execution_device)


def prepare_phase(pipe, phase):
    if not getattr(pipe, 'component_offload', False):
        return
    if phase not in ('encode', 'denoise', 'decode'):
        raise ValueError(f'Unknown inference phase: {phase}')
    active = {'unet'} if phase == 'denoise' else {'vae'}
    if phase == 'decode':
        active.add('trans_vae')
    # Release inactive weights before loading the next component. NF4 parameters
    # keep their quantization state; never cast them or combine with group hooks.
    modules = list(pipe_modules(pipe))
    cpu_vae = getattr(pipe, 'vae_on_cpu', False)
    for name, module in modules:
        if cpu_vae and name in ('vae', 'trans_vae'):
            if getattr(module, 'dtype', None) == torch.float32:
                module.to('cpu')
            else:
                module.to(device='cpu', dtype=torch.float32)
        elif name not in active:
            module.to('cpu')
    # Return the previous phase's cached allocator segments to CUDA before the
    # active weights land: without this the caching allocator keeps multi-GB of
    # idle segments across phase boundaries, inflating reserved (and tripping
    # the per-process budget) far above live allocation.
    gc.collect()
    torch.cuda.empty_cache()
    for name, module in modules:
        if name in active and not (cpu_vae and name in ('vae', 'trans_vae')):
            module.to(pipe.execution_device)
