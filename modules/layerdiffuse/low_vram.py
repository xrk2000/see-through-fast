"""Inference-only frame microbatches and CPU skip storage.

No parameter, dtype, quantization state or cross-frame operation is changed.
CPU transfers are deliberately synchronous; no pinned buffers or hidden workers.
"""
import torch


def enabled(module):
    return bool(getattr(module, 'low_vram', False)) and not module.training and not torch.is_grad_enabled()


def _slice_batch(value, start, end, batch):
    if isinstance(value, torch.Tensor):
        return value[start:end] if value.ndim and value.shape[0] == batch else value
    if isinstance(value, dict):
        return {key: _slice_batch(item, start, end, batch) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_slice_batch(item, start, end, batch) for item in value)
    if isinstance(value, list):
        return [_slice_batch(item, start, end, batch) for item in value]
    return value


def framewise(function, hidden_states, *args, **kwargs):
    """Run batch-independent tensor operations one frame at a time.

    Call only in inference. Preallocate the result instead of retaining a list
    of GPU chunks and concatenating a second full-sized tensor afterward.
    """
    batch = hidden_states.shape[0]
    if not getattr(function, 'frame_microbatch', False) or batch <= 1:
        return function(hidden_states, *args, **kwargs)
    result = None
    for start in range(batch):
        chunk = function(hidden_states[start:start + 1],
                         *(_slice_batch(arg, start, start + 1, batch) for arg in args),
                         **{key: _slice_batch(value, start, start + 1, batch) for key, value in kwargs.items()})
        if result is None:
            result = chunk.new_empty((batch, *chunk.shape[1:]))
        result[start:start + 1].copy_(chunk)
        del chunk
    return result


def store_skip(tensor):
    """Keep pending residuals in host memory without changing their precision."""
    return tensor.to(device='cpu')


def resnet_with_skip(resnet, hidden_states, skip, temb=None):
    """Transfer/concatenate only the skip frame that is about to be consumed."""
    def compute(frame, residual, embedding):
        residual = residual.to(device=frame.device)
        return resnet(torch.cat((frame, residual), dim=1), embedding)
    compute.frame_microbatch = getattr(resnet, 'frame_microbatch', False)
    return framewise(compute, hidden_states, skip, temb)


def plain_down(block, hidden_states, temb=None):
    """Inference equivalent of Diffusers DownBlock2D with host-stored skips."""
    output_states = ()
    for resnet in block.resnets:
        hidden_states = framewise(resnet, hidden_states, temb)
        output_states += (store_skip(hidden_states),)
    if block.downsamplers is not None:
        for downsampler in block.downsamplers:
            hidden_states = framewise(downsampler, hidden_states)
        output_states += (store_skip(hidden_states),)
    return hidden_states, output_states


def plain_up(block, hidden_states, res_hidden_states_tuple, temb=None, upsample_size=None):
    """Inference equivalent of Diffusers UpBlock2D, consuming one skip at a time."""
    if all(getattr(block, name, None) for name in ('s1', 's2', 'b1', 'b2')):
        raise ValueError('low_vram does not support FreeU')
    for resnet in block.resnets:
        skip = res_hidden_states_tuple[-1]
        res_hidden_states_tuple = res_hidden_states_tuple[:-1]
        hidden_states = resnet_with_skip(resnet, hidden_states, skip, temb)
        del skip
    if block.upsamplers is not None:
        for upsampler in block.upsamplers:
            hidden_states = framewise(upsampler, hidden_states, upsample_size)
    return hidden_states
