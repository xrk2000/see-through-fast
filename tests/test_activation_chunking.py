"""Small CPU tests for inference-only activation chunking; no checkpoints needed."""

import pytest
import torch

from modules.layerdiffuse.transformer3d import CrossFrameTransformerBlock, Transformer3DModel


def configure_chunks(module, size):
    for child in module.modules():
        if hasattr(child, "activation_chunk_size"):
            child.activation_chunk_size = size


def make_temporal(cross_attention_dim=None):
    torch.manual_seed(7)
    return CrossFrameTransformerBlock(
        dim=8,
        time_mix_inner_dim=8,
        num_attention_heads=2,
        attention_head_dim=4,
        cross_attention_dim=cross_attention_dim,
    ).eval()


@pytest.mark.parametrize("frames", [11, 13, 20])
def test_temporal_chunks_keep_complete_frames_and_tail(frames):
    block = make_temporal()
    x = torch.randn(2 * frames, 5, 8)
    original_keys = tuple(block.state_dict())
    with torch.no_grad():
        expected = block(x, num_frames=frames)
        seen = []
        hook = block.ff_in.register_forward_pre_hook(lambda _, args: seen.append(tuple(args[0].shape)))
        try:
            block.activation_chunk_size = 3
            actual = block(x, num_frames=frames)
        finally:
            hook.remove()
    assert seen == [(3, frames, 8)] * 3 + [(1, frames, 8)]
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert tuple(block.state_dict()) == original_keys


def test_temporal_can_be_disabled_and_setter_honors_dimension():
    block = make_temporal()
    block.set_chunk_feed_forward(2, dim=0)
    assert (block._chunk_size, block._chunk_dim) == (2, 0)
    block.set_chunk_feed_forward(None)
    assert block._chunk_dim == 1
    x = torch.randn(6, 5, 8)
    with torch.no_grad():
        expected = block(x, num_frames=3)
        block.activation_chunk_size = 3
        block(x, num_frames=3)
        block.activation_chunk_size = 0
        actual = block(x, num_frames=3)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_cross_attention_keeps_original_batch_behavior():
    block = make_temporal(cross_attention_dim=6)
    x = torch.randn(6, 5, 8)
    context = torch.randn(10, 2, 6)
    with torch.no_grad():
        expected = block(x, num_frames=3, encoder_hidden_states=context)
        seen = []
        hook = block.ff_in.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape[0]))
        try:
            block.activation_chunk_size = 3
            actual = block(x, num_frames=3, encoder_hidden_states=context)
        finally:
            hook.remove()
    assert seen == [10]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("training", [False, True])
def test_grad_enabled_temporal_preserves_outputs_and_parameter_gradients(training):
    block = make_temporal().train(training)
    x = torch.randn(6, 5, 8)

    def run(size):
        block.zero_grad(set_to_none=True)
        block.activation_chunk_size = size
        inputs = x.clone().requires_grad_(True)
        seen = []
        hook = block.ff_in.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape[0]))
        try:
            out = block(inputs, num_frames=3)
            out.square().mean().backward()
        finally:
            hook.remove()
        grads = {name: p.grad.clone() for name, p in block.named_parameters() if p.grad is not None}
        return out.detach(), inputs.grad, grads, seen

    expected, input_grad, param_grads, _ = run(0)
    actual, chunk_input_grad, chunk_param_grads, seen = run(3)
    assert seen == [10]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(chunk_input_grad, input_grad, rtol=0, atol=0)
    assert chunk_param_grads.keys() == param_grads.keys()
    for name in param_grads:
        torch.testing.assert_close(chunk_param_grads[name], param_grads[name], rtol=0, atol=0)


def make_spatial():
    torch.manual_seed(11)
    return Transformer3DModel(
        num_attention_heads=2,
        attention_head_dim=4,
        in_channels=8,
        num_layers=1,
        norm_num_groups=4,
        cross_attention_dim=6,
    ).eval()


def test_spatial_ffn_uses_largest_divisor_and_restores_existing_settings():
    model = make_spatial()
    x = torch.randn(6, 8, 3, 5)
    context = torch.randn(6, 2, 6)
    block = model.transformer_blocks[0]
    block.set_chunk_feed_forward(2, dim=0)
    keys = tuple(model.state_dict())
    with torch.no_grad():
        expected = model(x, encoder_hidden_states=context, num_frames=3).sample
        seen = []
        hook = block.ff.register_forward_pre_hook(lambda _, args: seen.append(tuple(args[0].shape)))
        try:
            configure_chunks(model, 4)  # 15 tokens -> largest divisor <= 4 is 3.
            actual = model(x, encoder_hidden_states=context, num_frames=3).sample
        finally:
            hook.remove()
        assert seen == [(6, 3, 8)] * 5
        assert (block._chunk_size, block._chunk_dim) == (2, 0)
        configure_chunks(model, 0)
        disabled = model(x, encoder_hidden_states=context, num_frames=3).sample
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(disabled, expected, rtol=0, atol=0)
    assert tuple(model.state_dict()) == keys
    assert "activation_chunk_size" not in model.config


def test_spatial_restores_ffn_settings_after_exception():
    model = make_spatial()
    block = model.transformer_blocks[0]
    previous = (block._chunk_size, block._chunk_dim)
    model.activation_chunk_size = 4

    def fail(_, args):
        raise RuntimeError("expected test failure")

    hook = block.register_forward_pre_hook(fail)
    try:
        with torch.no_grad(), pytest.raises(RuntimeError, match="expected test failure"):
            model._forward_spatial(block, torch.randn(2, 15, 8))
    finally:
        hook.remove()
    assert (block._chunk_size, block._chunk_dim) == previous


@pytest.mark.parametrize("grad_enabled,training", [(True, True), (True, False), (False, True)])
def test_spatial_chunk_configuration_does_not_change_training_path(grad_enabled, training):
    model = make_spatial().train(training)
    configure_chunks(model, 4)
    block = model.transformer_blocks[0]
    seen = []
    hook = block.ff.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape[1]))
    try:
        with torch.set_grad_enabled(grad_enabled):
            out = model(
                torch.randn(6, 8, 3, 5),
                encoder_hidden_states=torch.randn(6, 2, 6),
                num_frames=3,
            ).sample
            if grad_enabled:
                out.square().mean().backward()
    finally:
        hook.remove()
    assert seen == [15]
    assert block._chunk_size is None
