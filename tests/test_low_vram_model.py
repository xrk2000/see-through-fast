"""Real small UNet checks: frame independence, skips and unchanged training."""
import pytest
import torch

from modules.layerdiffuse.layerdiff3d import UNetFrameConditionModel
from modules.layerdiffuse.transformer3d import CrossFrameTransformerBlock
from modules.layerdiffuse.low_vram import framewise, store_skip


def make_model():
    torch.manual_seed(19)
    return UNetFrameConditionModel(
        in_channels=4, out_channels=4, block_out_channels=(8, 16),
        down_block_types=('DownBlock2D', 'CrossFrameAttnDownBlock'),
        up_block_types=('CrossFrameAttnUpBlock', 'UpBlock2D'),
        mid_block_type='UNetMidBlockCrossFrameAttn', layers_per_block=1,
        norm_num_groups=4, cross_attention_dim=8, attention_head_dim=2,
        use_linear_projection=True,
    ).eval()


def set_low(model, value, microbatch=False):
    for module in model.modules():
        module.low_vram = value
        module.frame_microbatch = microbatch
        if hasattr(module, 'activation_chunk_size'):
            module.activation_chunk_size = 3


@pytest.mark.parametrize('microbatch', [False, True])
@pytest.mark.parametrize('frames', [1, 3, 11, 13])
@pytest.mark.parametrize('size', [(8, 8), (9, 7)])
def test_low_vram_matches_real_unet_and_preserves_full_temporal_frames(frames, size, microbatch):
    model = make_model()
    sample = torch.randn(1, frames, 4, *size)
    context = torch.randn(frames, 4, 8)
    keys = tuple(model.state_dict())
    with torch.no_grad():
        set_low(model, False)
        expected = model(sample, torch.tensor(5), context).sample
        set_low(model, True, microbatch)
        seen = []
        hooks = [module.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape[0]))
                 for module in model.modules() if isinstance(module, CrossFrameTransformerBlock)]
        try:
            actual = model(sample, torch.tensor(5), context).sample
        finally:
            for hook in hooks: hook.remove()
        assert seen and set(seen) == {frames}
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        assert tuple(model.state_dict()) == keys
        set_low(model, False)
        torch.testing.assert_close(model(sample, torch.tensor(5), context).sample, expected, rtol=0, atol=0)


def test_flag_does_not_change_gradient_enabled_path():
    model = make_model()
    sample = torch.randn(1, 3, 4, 8, 8)
    context = torch.randn(3, 4, 8)
    def run(flag):
        set_low(model, flag)
        model.zero_grad(set_to_none=True)
        x = sample.clone().requires_grad_(True)
        result = model(x, torch.tensor(5), context).sample
        result.square().mean().backward()
        return result.detach(), x.grad, model.conv_in.weight.grad.clone()
    for actual, expected in zip(run(True), run(False)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_framewise_slices_nested_conditioning_and_keeps_shared_arguments():
    x = torch.randn(5, 2, 3)
    context = torch.randn(5, 2, 3)
    scalar = torch.tensor(2.)
    sizes = []
    def fn(chunk, *, conditioning):
        sizes.append(chunk.shape[0])
        assert conditioning['scale'] is scalar
        return chunk + conditioning['context'] * scalar
    fn.frame_microbatch = True
    with torch.no_grad():
        actual = framewise(fn, x, conditioning={'context': context, 'scale': scalar})
    assert sizes == [1] * 5
    torch.testing.assert_close(actual, x + context * scalar, rtol=0, atol=0)
    saved = store_skip(x)
    assert saved.device.type == 'cpu' and saved.dtype == x.dtype
    torch.testing.assert_close(saved, x, rtol=0, atol=0)
