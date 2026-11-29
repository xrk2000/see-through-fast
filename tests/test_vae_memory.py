"""CPU regression tests exercising real methods with scoped fake dependencies."""
from __future__ import annotations

import gc
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import torch

from modules.layerdiffuse import vae as vae_module
from modules.marigold import marigold_depth_pipeline as marigold_module


def bind_methods(test_case, module, class_name, names, namespace):
    """Use the real function/descriptor objects, restoring globals after each test."""
    patcher = patch.dict(module.__dict__, namespace)
    patcher.start()
    test_case.addCleanup(patcher.stop)
    owner = getattr(module, class_name)
    return {name: owner.__dict__[name] for name in names}


class TransparentMemoryTests(unittest.TestCase):
    def make_decoder(self):
        namespace = {"torch": torch, "np": np}
        namespace["checkerboard"] = lambda shape: np.zeros(shape, dtype=np.float32)
        namespace["cv2"] = SimpleNamespace(INTER_NEAREST=0, resize=lambda array, size, interpolation: np.zeros(size[::-1], dtype=np.float32))
        methods = bind_methods(self, vae_module, "TransparentVAEDecoder", ["estimate_augmented", "_decode_chunk", "forward"], namespace)
        decoder = type("Decoder", (), methods)()
        decoder.dtype = torch.float32
        decoder.estimate_single_pass = lambda pixel, latent, rgb_cond=None: torch.cat([pixel[:, :1], pixel], dim=1)
        return decoder

    def test_identity_augmentation_is_single_pass_without_copies(self):
        decoder = self.make_decoder()
        pixel = torch.tensor([[[[-1., .25, 2.]]]])
        latent = torch.zeros(1, 4, 1, 3)
        cond = torch.ones_like(pixel)
        calls = []
        def estimate(p, z, rgb_cond=None):
            self.assertIs(p, pixel)
            self.assertIs(z, latent)
            self.assertIs(rgb_cond, cond)
            calls.append(1)
            return p
        decoder.estimate_single_pass = estimate
        with patch.object(torch, "stack", side_effect=AssertionError("unnecessary stack")), patch.object(torch, "median", side_effect=AssertionError("unnecessary median")):
            result = decoder.estimate_augmented(pixel, latent, cond)
        self.assertEqual(calls, [1])
        torch.testing.assert_close(result, pixel.clip(0, 1))

    def test_numpy_chunk_releases_previous_device_temporaries(self):
        decoder = self.make_decoder()
        refs = []
        calls = []
        def decode(latent):
            self.assertTrue(all(ref() is None for ref in refs))
            calls.append(len(latent))
            return SimpleNamespace(sample=torch.zeros(len(latent), 3, 64, 64))
        def estimate(pixel, latent, rgb_cond=None):
            y = torch.cat([pixel[:, :1], pixel], dim=1)
            refs.extend([weakref.ref(pixel), weakref.ref(y)])
            return y
        decoder.estimate_augmented = estimate
        results, visuals = decoder.forward(SimpleNamespace(decode=decode), torch.zeros(5, 4, 8, 8), batch_size=2, skip_vis=False, mask=torch.tensor(.5))
        self.assertEqual(calls, [2, 2, 1])
        self.assertEqual(len(results), 5)
        self.assertEqual(len(visuals), 5)
        self.assertTrue(all(ref() is None for ref in refs))
        self.assertEqual(results[0].dtype, np.uint8)
        np.testing.assert_array_equal(results[0][0, 0], [127, 127, 127, 63])
        np.testing.assert_array_equal(visuals[0][0, 0], [117, 117, 117])

    def test_tensor_and_return_rgb_preserve_outputs(self):
        decoder = self.make_decoder()
        sd_vae = SimpleNamespace(decode=lambda z: SimpleNamespace(sample=z[:, :3]))
        latent = torch.linspace(-1, 1, 5 * 4 * 8 * 8).reshape(5, 4, 8, 8)
        rgb, results, visuals = decoder.forward(sd_vae, latent, return_type="tensor", return_rgb=True, batch_size=2)
        expected_rgb = latent[:, :3] * .5 + .5
        torch.testing.assert_close(rgb, expected_rgb)
        torch.testing.assert_close(torch.cat(results), torch.cat([expected_rgb[:, :1], expected_rgb], dim=1).clip(0, 1))
        self.assertEqual(visuals, [])
        self.assertTrue(all(item.shape == (1, 4, 8, 8) for item in results))
        _, visuals = decoder.forward(sd_vae, latent, batch_size=2, skip_vis=True)
        self.assertEqual(visuals, [])


class MarigoldMemoryTests(unittest.TestCase):
    def test_text_cache_detaches_and_unloads_on_later_request(self):
        class Encoder(torch.nn.Module):
            device = torch.device("cpu")
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1, 2, 3))
                self.calls = 0
                self.cpu_calls = 0
            def forward(self, ids):
                self.calls += 1
                self.grad_enabled = torch.is_grad_enabled()
                return (self.weight * 2,)
            def cpu(self):
                self.cpu_calls += 1
                return super().cpu()
        class Tokenizer:
            model_max_length = 77
            def __call__(self, *args, **kwargs):
                return SimpleNamespace(input_ids=torch.zeros(1, 2, dtype=torch.long))
        methods = bind_methods(self, marigold_module, "MarigoldDepthPipeline", ["encode_empty_text", "cache_tag_embeds"], {"torch": torch, "gc": gc})
        pipe = type("Pipeline", (), methods)()
        encoder = Encoder()
        pipe.text_encoder, pipe.tokenizer = encoder, Tokenizer()
        pipe.empty_text_embed, pipe.dtype = None, torch.float32
        with patch.object(torch.cuda, "empty_cache") as empty_cache:
            pipe.cache_tag_embeds(False)
            self.assertIs(pipe.text_encoder, encoder)
            self.assertFalse(encoder.grad_enabled)
            self.assertIsNone(pipe.empty_text_embed.grad_fn)
            self.assertFalse(pipe.empty_text_embed.requires_grad)
            self.assertEqual(pipe.empty_text_embed.device.type, "cpu")
            pipe.cache_tag_embeds(True)
            self.assertIsInstance(pipe.text_encoder, torch.nn.Identity)
            pipe.cache_tag_embeds(True)
            del pipe.text_encoder
            pipe.cache_tag_embeds(True)
            self.assertEqual(encoder.calls, 1)
            self.assertEqual(encoder.cpu_calls, 1)
            self.assertEqual(empty_cache.call_count, 1)

    def make_pipeline(self, is_3d=True):
        events = []
        unet_input_refs, noise_refs, decode_refs = [], [], []
        class FrameModel:
            dtype = torch.float32
            device = torch.device("cpu")
            def __call__(self, x, timestep, encoder_hidden_states):
                self_outer.assertTrue(all(ref() is None for ref in noise_refs))
                self_outer.assertEqual(x.device, encoder_hidden_states.device)
                unet_input_refs.append(weakref.ref(x))
                # Independent noise storage, including the frame-model batch axis.
                shape = (*x.shape[:-3], 4, *x.shape[-2:])
                noise = torch.full(shape, .25)
                noise_refs.append(weakref.ref(noise))
                return SimpleNamespace(sample=noise)
        class FlatModel:
            dtype, device = torch.float32, torch.device("cpu")
            __call__ = FrameModel.__call__
        class Scheduler:
            def set_timesteps(self, steps, device):
                self.timesteps = torch.arange(steps, device=device)
            def step(self, noise, t, latent, generator):
                self_outer.assertTrue(all(ref() is None for ref in unet_input_refs))
                return SimpleNamespace(prev_sample=latent - noise)
        class Progress:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def update(self): pass
        def prepare(pipe, phase):
            events.append(("prepare", phase))
            pipe.execution_device = torch.device("cpu")
        namespace = {"torch": torch, "UNetFrameConditionModel": FrameModel, "mark_phase": lambda pipe, name: events.append(("mark", name)), "prepare_phase": prepare}
        methods = bind_methods(self, marigold_module, "MarigoldDepthPipeline", ["device", "single_infer"], namespace)
        pipe = type("Pipeline", (), methods)()
        self_outer = self
        pipe.unet = FrameModel() if is_3d else FlatModel()
        pipe.scheduler = Scheduler()
        pipe.empty_text_embed = torch.ones(1, 2, 3)
        pipe.progress_bar = lambda total: Progress()
        pipe.decode_chunk = 2
        pipe.decode_calls = []
        def decode(latent):
            self.assertFalse(torch.is_grad_enabled())
            self.assertTrue(all(ref() is None for ref in decode_refs))
            result = latent.mean(dim=1, keepdim=True)
            decode_refs.append(weakref.ref(result))
            pipe.decode_calls.append(len(latent))
            return result
        pipe.decode_depth = decode
        return pipe, events

    def test_chunked_decode_matches_reference_and_preserves_rng(self):
        for is_3d, count in [(True, 5), (True, 1), (False, 3)]:
            with self.subTest(is_3d=is_3d, count=count):
                pipe, events = self.make_pipeline(is_3d)
                generator = torch.Generator(device="cpu").manual_seed(123)
                reference_generator = torch.Generator(device="cpu").manual_seed(123)
                expected = torch.randn((count, 4, 3, 3), generator=reference_generator)
                expected = ((expected - .5).mean(dim=1, keepdim=True).clip(-1, 1) + 1) / 2
                # Only the denoiser concatenation is needed; decoding must not cat.
                original_cat = torch.cat
                cat_calls = []
                def record_cat(*args, **kwargs):
                    cat_calls.append(kwargs.get("dim", 0))
                    return original_cat(*args, **kwargs)
                with patch.object(torch, "cat", side_effect=record_cat):
                    actual = pipe.single_infer(torch.ones(count, 8, 3, 3), 2, generator)
                torch.testing.assert_close(actual, expected)
                self.assertTrue(torch.equal(generator.get_state(), reference_generator.get_state()))
                self.assertEqual(cat_calls, [1, 1])
                self.assertEqual(pipe.decode_calls, [2, 2, 1] if is_3d and count == 5 else [count])
                self.assertEqual(events, [("mark", "depth_denoise"), ("prepare", "denoise"), ("mark", "depth_decode"), ("prepare", "decode"), ("mark", "depth_postprocess")])
                # A later ensemble batch must re-enter denoising after decoding.
                pipe.single_infer(torch.ones(count, 8, 3, 3), 1, torch.Generator().manual_seed(1))
                self.assertEqual(events[5:7], [("mark", "depth_denoise"), ("prepare", "denoise")])

    def test_pipeline_encoding_branches_and_single_result_avoid_concat(self):
        for mode in ("img_list", "image", "latent"):
            with self.subTest(mode=mode):
                pipe, events = self.make_pipeline(is_3d=mode == "img_list")
                encode_refs, encode_sizes, batch_resolutions = [], [], []
                def encode(vae, rgb_in):
                    self.assertEqual(events[-1], ("prepare", "encode"))
                    self.assertTrue(all(ref() is None for ref in encode_refs))
                    encode_refs.append(weakref.ref(rgb_in))
                    encode_sizes.append(len(rgb_in))
                    return torch.nn.functional.avg_pool2d(rgb_in.mean(dim=1, keepdim=True), 8).repeat(1, 4, 1, 1)
                def batch_size(**kwargs):
                    batch_resolutions.append(kwargs["input_res"])
                    return 1
                class FakeImage:
                    pass
                namespace = {
                    "torch": torch, "np": np, "Image": SimpleNamespace(Image=FakeImage),
                    "UNetFrameConditionModel": type(pipe.unet) if mode == "img_list" else type("UnusedFrame", (), {}),
                    "mark_phase": lambda pipe, name: events.append(("mark", name)),
                    "prepare_phase": lambda pipe, phase: events.append(("prepare", phase)),
                    "get_tv_resample_method": lambda name: name,
                    "pad_rgb_torch": lambda x, return_format: x,
                    "img2tensor": lambda img, dim_order: torch.from_numpy(img).movedim(-1, 0),
                    "encode_rgb": encode, "find_batch_size": batch_size,
                    "TensorDataset": torch.utils.data.TensorDataset,
                    "DataLoader": torch.utils.data.DataLoader,
                    "MarigoldDepthOutput": SimpleNamespace,
                }
                methods = bind_methods(self, marigold_module, "MarigoldDepthPipeline", ["__call__"], namespace)
                type(pipe).__call__ = methods["__call__"]
                pipe.vae = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)
                pipe.encode_rgb = lambda rgb: encode(pipe.vae, rgb)
                pipe.default_processing_resolution = 0
                pipe.default_denoising_steps = 2
                pipe.dtype = torch.float32
                pipe.encode_chunk = 2
                pipe._check_inference_step = lambda steps: None
                kwargs = {"match_input_res": False, "color_map": None, "generator": torch.Generator().manual_seed(1)}
                if mode == "img_list":
                    kwargs["img_list"] = [np.full((16, 16, 4), 128, dtype=np.uint8) for _ in range(5)]
                elif mode == "image":
                    kwargs["input_image"] = torch.full((1, 3, 16, 16), 128, dtype=torch.uint8)
                else:
                    kwargs["cond_latent"] = torch.ones(1, 8, 2, 2)
                with patch.object(torch, "concat", side_effect=AssertionError("single result must not concat")), patch.object(torch.cuda, "empty_cache"):
                    output = pipe(**kwargs)
                self.assertIsInstance(output.depth_np, np.ndarray)
                self.assertTrue(all(ref() is None for ref in encode_refs))
                self.assertEqual(encode_sizes, [2, 2, 1, 1] if mode == "img_list" else [1] if mode == "image" else [])
                if mode != "latent":
                    self.assertEqual(events[:2], [("mark", "depth_encode"), ("prepare", "encode")])
                else:
                    self.assertNotIn(("prepare", "encode"), events)
                if mode != "img_list":
                    self.assertEqual(batch_resolutions, [16])

    def test_device_uses_execution_device_before_unet_device(self):
        pipe, _ = self.make_pipeline()
        self.assertEqual(pipe.device, torch.device("cpu"))
        pipe.execution_device = "cuda:3"
        self.assertEqual(pipe.device, torch.device("cuda:3"))  # No CUDA allocation.

    def test_trace_does_not_reset_global_peak(self):
        pipe, _ = self.make_pipeline()
        with patch.object(torch.cuda, "reset_peak_memory_stats",
                          side_effect=AssertionError("pipeline must not reset global peak")) as reset:
            pipe.single_infer(torch.ones(2, 8, 3, 3), 1, torch.Generator(device="cpu").manual_seed(7))
        reset.assert_not_called()

    def test_denoise_frame_chunking_is_bit_identical_to_full_batch(self):
        # Frames are flattened to the UNet batch axis; chunked calls must be
        # indistinguishable from the full-batch call (same seed, same output).
        class InputModel:
            dtype, device = torch.float32, torch.device("cpu")
            def __call__(self, x, timestep, encoder_hidden_states):
                # 3D layout: [1, frames, C, h, w] with per-frame text rows.
                assert x.shape[1] == encoder_hidden_states.shape[0]
                noise = x.new_zeros(*x.shape[:-3], 4, *x.shape[-2:])
                noise[:, :, 0] = x[:, :, 0]  # frame-correlated output
                return SimpleNamespace(sample=noise)
        class Scheduler:
            def set_timesteps(self, steps, device):
                self.timesteps = torch.arange(steps, device=device)
            def step(self, noise, t, latent, generator):
                return SimpleNamespace(prev_sample=latent - noise)
        class Progress:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def update(self): pass
        namespace = {"torch": torch, "UNetFrameConditionModel": InputModel,
                     "mark_phase": lambda *args: None,
                     "prepare_phase": lambda pipe, phase: setattr(pipe, "execution_device", torch.device("cpu"))}
        methods = bind_methods(self, marigold_module, "MarigoldDepthPipeline", ["device", "single_infer"], namespace)
        def make(chunk):
            pipe = type("Pipeline", (), methods)()
            pipe.unet = InputModel()
            pipe.scheduler = Scheduler()
            pipe.empty_text_embed = torch.ones(1, 2, 3)
            pipe.progress_bar = lambda total: Progress()
            pipe.decode_depth = lambda latent: latent.mean(dim=1, keepdim=True)
            if chunk:
                pipe.denoise_chunk = chunk
            return pipe
        count, steps = 5, 2
        cond = torch.randn(count, 8, 3, 3)
        reference_generator = torch.Generator(device="cpu").manual_seed(9)
        reference = make(0).single_infer(cond, steps, reference_generator)
        for chunk in (1, 2, 4, 8, 20):
            with self.subTest(chunk=chunk):
                generator = torch.Generator(device="cpu").manual_seed(9)
                actual = make(chunk).single_infer(cond, steps, generator)
                self.assertTrue(torch.equal(reference, actual))
                self.assertTrue(torch.equal(generator.get_state(), reference_generator.get_state()))


if __name__ == "__main__":
    unittest.main()
