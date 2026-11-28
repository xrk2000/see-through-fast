"""CPU VAE RNG and diagnostic behavior, without model weights or CUDA."""
from types import SimpleNamespace
import pytest
import torch

from modules.layerdiffuse.vae import TransparentVAEEncoder, TransparentVAEDecoder, cpu_vae_attention


def test_explicit_posterior_noise_preserves_requested_rng_and_dtype():
    mean = torch.ones(1, 4, 3, 5)
    std = torch.full_like(mean, .1)
    def forbidden():
        raise AssertionError('Must not sample from a different implicit RNG')
    dist = SimpleNamespace(mean=mean, std=std, sample=forbidden)
    vae = SimpleNamespace(encode=lambda x: SimpleNamespace(latent_dist=dist))
    torch.manual_seed(123)
    noise = torch.randn(mean.shape, dtype=torch.bfloat16)
    next_noise = torch.randn(3)
    torch.manual_seed(123)
    actual = TransparentVAEEncoder.encode(SimpleNamespace(), torch.ones(1,4,3,5), vae,
                                         use_offset=False, sample_device='cpu', sample_dtype=torch.bfloat16)
    torch.testing.assert_close(actual, mean + std * noise.float(), rtol=0, atol=0)
    torch.testing.assert_close(torch.randn(3), next_noise, rtol=0, atol=0)


def test_default_posterior_sampling_is_unchanged():
    expected = torch.ones(1,4,2,2)
    dist = SimpleNamespace(sample=lambda: expected)
    vae = SimpleNamespace(encode=lambda x: SimpleNamespace(latent_dist=dist))
    actual = TransparentVAEEncoder.encode(SimpleNamespace(), torch.ones(1,4,2,2), vae, use_offset=False)
    assert actual is expected


def test_decode_diagnostics_use_existing_trace_and_do_not_retain_it():
    class Decoder:
        dtype = torch.float32
        forward = TransparentVAEDecoder.forward
        _decode_chunk = TransparentVAEDecoder._decode_chunk
        def estimate_augmented(self, pixel, latent, rgb_cond=None):
            return torch.cat((torch.ones_like(pixel[:, :1]), pixel), dim=1)
    decoder = Decoder()
    calls = []
    trace = SimpleNamespace(begin=calls.append)
    vae = SimpleNamespace(decode=lambda x: SimpleNamespace(sample=x[:, :3]))
    results, _ = decoder.forward(vae, torch.zeros(3,4,8,8), batch_size=1, skip_vis=True,
                                 memory_trace=trace, phase='body')
    assert len(results) == 3
    assert calls == ['body_sd_vae','body_transparent_vae'] * 3
    assert not hasattr(decoder, 'memory_trace')


def test_cpu_attention_policy_restores_backend_flags_after_error():
    before = torch.backends.cuda.math_sdp_enabled()
    with pytest.raises(RuntimeError, match='expected'):
        with cpu_vae_attention(True):
            assert not torch.backends.cuda.math_sdp_enabled()
            q = torch.randn(1,1,8,16)
            assert torch.isfinite(torch.nn.functional.scaled_dot_product_attention(q,q,q)).all()
            raise RuntimeError('expected')
    assert torch.backends.cuda.math_sdp_enabled() == before
