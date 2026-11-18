"""Component placement for sequential inference, independent of weight precision."""
import torch


def pipe_modules(pipe):
    for name in ('unet', 'vae', 'trans_vae', 'text_encoder', 'text_encoder_2'):
        module = getattr(pipe, name, None)
        if module is not None and not isinstance(module, torch.nn.Identity):
            yield name, module


def configure_pipeline(pipe, activation_chunk_size=1024, component_offload=True,
                       compile_unet=False, group_offload=False):
    if activation_chunk_size < 0:
        raise ValueError('activation_chunk_size must be nonnegative')
    pipe.execution_device = torch.device('cuda')
    pipe.component_offload = component_offload and not (compile_unet or group_offload)
    pipe.uses_group_offload = group_offload
    size = 0 if compile_unet else activation_chunk_size
    for module in pipe.unet.modules():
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
    for name, module in modules:
        if name not in active:
            module.to('cpu')
    for name, module in modules:
        if name in active:
            module.to(pipe.execution_device)
