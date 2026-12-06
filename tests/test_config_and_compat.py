"""Shared configuration and legacy adapters preserve public input semantics."""
import importlib
from types import SimpleNamespace

import numpy as np
import pytest

from seethrough.config import InferenceConfig, normalize_web_config


def test_cli_auto_defaults_and_explicit_zero_are_distinct():
    calls = []
    def recommend():
        calls.append(1)
        return {'nf4': True, 'resolution': 1536, 'export_size': 2048}
    auto = InferenceConfig().resolve(recommend, lambda: True).config
    assert (auto.nf4, auto.resolution, auto.export_size) == (True, 1536, 2048)
    explicit = InferenceConfig(nf4=False, resolution=768, export_size=0, vram_limit_gb=0, resolution_depth=768)
    actual = explicit.resolve(recommend, lambda: (_ for _ in ()).throw(AssertionError('NF4 should not be probed'))).config
    assert actual == explicit and actual.export_size == 0 and actual.vram_limit_gb == 0
    assert calls == [1]


def test_upscaler_is_enum_with_legacy_bool_compat():
    assert normalize_web_config({})['upscaler'] == 'off'
    assert normalize_web_config({'upscaler': 'seedvr2'})['upscaler'] == 'seedvr2'
    assert normalize_web_config({'upscaler': 'cugan'})['upscaler'] == 'cugan'
    assert normalize_web_config({'upscaler': '1'})['upscaler'] == 'cugan', '旧复选框值兼容'
    assert normalize_web_config({'upscaler': True})['upscaler'] == 'cugan'
    assert normalize_web_config({'upscaler': 'OFF'})['upscaler'] == 'off'
    with pytest.raises(ValueError):
        normalize_web_config({'upscaler': 'realesrgan'})


def test_cli_upscaler_flag_forms():
    from seethrough.cli import parse_args
    assert parse_args(['--srcp', 'x.png']).upscaler == 'off'
    assert parse_args(['--srcp', 'x.png', '--upscaler']).upscaler == 'cugan'
    assert parse_args(['--srcp', 'x.png', '--upscaler', 'seedvr2']).upscaler == 'seedvr2'
    with pytest.raises(SystemExit):
        parse_args(['--srcp', 'x.png', '--upscaler', 'realesrgan'])


def test_http_missing_nf4_keeps_legacy_false():
    cfg = normalize_web_config({})
    assert cfg['nf4'] is False and cfg['resolution'] == 2048 and cfg['export_size'] == 0
    assert cfg['activation_chunk_size'] == 1024 and cfg['vram_limit_gb'] is None
    assert normalize_web_config({'activation_chunk_size': '0', 'vram_limit_gb': '0'})['vram_limit_gb'] == 0


def test_effective_nf4_mode_conflicts_have_one_resolution_policy():
    cfg = InferenceConfig(nf4=True, resolution=1536, export_size=2048, compile=True, group_offload=True)
    resolved = cfg.resolve(lambda: {}, lambda: True)
    assert resolved.config.nf4 is True
    assert not resolved.config.compile and not resolved.config.group_offload
    assert resolved.stage_offload and len(resolved.notices) == 2
    assert cfg.compile and cfg.group_offload  # Original requested values are immutable.


def test_nf4_auto_fallback_and_explicit_failure():
    resolved = InferenceConfig().resolve(lambda: {'nf4': True, 'resolution': 768, 'export_size': 1024}, lambda: False)
    assert resolved.config.nf4 is False and resolved.notices
    with pytest.raises(RuntimeError, match='NF4'):
        InferenceConfig(nf4=True, resolution=768, export_size=1024).resolve(lambda: {}, lambda: False)


@pytest.mark.parametrize('kwargs', [dict(steps=0), dict(depth_steps=0), dict(decode_batch=0),
                                   dict(resolution=0), dict(export_size=-1), dict(activation_chunk_size=-1),
                                   dict(vram_limit_gb=float('nan')), dict(vram_limit_gb=-1),
                                   dict(attention='unknown'), dict(nf4='true'), dict(steps=1.5)])
def test_invalid_application_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        InferenceConfig(**kwargs).validate()


def test_legacy_runtime_imports_use_the_same_implementation():
    from utils.memory import MemoryTrace as legacy_trace
    from seethrough.runtime.memory import MemoryTrace
    from utils.inference_memory import prepare_phase as legacy_prepare
    from seethrough.runtime.placement import prepare_phase
    from utils.memory_budget import configure_memory_budget as legacy_budget
    from seethrough.runtime.budget import configure_memory_budget
    assert legacy_trace is MemoryTrace
    assert legacy_prepare is prepare_phase
    assert legacy_budget is configure_memory_budget


def test_legacy_entry_delegates_without_second_pipeline_cache(monkeypatch):
    import run_infer
    from seethrough import compat
    fake = SimpleNamespace(_pipes={'layerdiff': 'owned'}, _pipe_config=('owned',), last_memory={'peak': 1},
                           run_single_staged=lambda **kwargs: iter([('complete', kwargs)]))
    monkeypatch.setattr(compat, '_DEFAULT_ENGINE', fake)
    assert run_infer._pipes is fake._pipes and run_infer._last_memory is fake.last_memory
    result = list(run_infer.run_single_staged('a.png', 'out', nf4=False, resolution=128, export_size=0,
                                             resolution_depth=128, steps=1, depth_steps=1, seed=42))
    assert result[0][1]['srcp'] == 'a.png' and result[0][1]['activation_chunk_size'] == 1024


def test_lama_branch_no_longer_imports_removed_debug_helper(monkeypatch):
    import sys
    from utils.torchcv import cluster_inpaint_part
    calls = []
    def fake_inpaint(img, mask):
        calls.append((img.shape, mask.shape))
        return img.copy()
    monkeypatch.setitem(sys.modules, 'annotators.lama_inpainter', SimpleNamespace(apply_inpaint=fake_inpaint))
    depth = np.full((16, 16), .25, dtype=np.float32)
    depth[:, 8:] = .75
    image = np.full((16, 16, 4), 255, dtype=np.uint8)
    result = cluster_inpaint_part(depth, np.ones((16, 16), dtype=bool), image, inpaint='lama')
    assert calls and result
