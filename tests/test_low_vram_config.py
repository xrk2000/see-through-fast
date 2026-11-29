"""CPU-only coverage for opt-in LayerDiff memory configuration and adapters."""
import io
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from seethrough.config import InferenceConfig, SUBMIT_PARAMETER_SCHEMA, effective_split_flags, normalize_web_config
from seethrough.runtime import placement


@pytest.mark.parametrize('enabled', [False, True])
def test_flags_preserve_explicit_false_zero_and_inference_settings(enabled):
    cfg = InferenceConfig(nf4=False, low_vram=enabled, vae_on_cpu=enabled, frame_microbatch=enabled,
                          resolution=2048, export_size=0, seed=0, steps=30,
                          depth_steps=4, resolution_depth=768,
                          activation_chunk_size=0, vram_limit_gb=0)
    def unexpected():
        pytest.fail('Explicit configuration must not invoke recommendations or NF4 detection')
    assert cfg.resolve(unexpected, unexpected).config == cfg
    assert cfg.as_dict()['low_vram'] is enabled
    assert cfg.as_dict()['vae_on_cpu'] is enabled
    assert cfg.as_dict()['frame_microbatch'] is enabled


def test_cli_defaults_and_opt_in_flags():
    from seethrough.cli import parse_args
    defaults = parse_args(['--srcp', 'image.png'])
    assert not defaults.low_vram and not defaults.vae_on_cpu and not defaults.frame_microbatch
    enabled = parse_args(['--srcp', 'image.png', '--low_vram', '--vae_on_cpu', '--frame_microbatch', '--seed', '0'])
    assert enabled.low_vram and enabled.vae_on_cpu and enabled.frame_microbatch and enabled.seed == 0
    for name in ('nf4', 'resolution', 'export_size', 'steps', 'depth_steps', 'resolution_depth'):
        assert getattr(enabled, name) == getattr(defaults, name)


@pytest.mark.parametrize('flag', ['low_vram', 'vae_on_cpu'])
@pytest.mark.parametrize('conflict', ['compile', 'group_offload', 'no_stage_offload'])
@pytest.mark.parametrize('nf4', [False, True])
def test_explicit_conflicts_are_not_silently_removed(flag, conflict, nf4):
    cfg = InferenceConfig(nf4=nf4, **{flag: True, conflict: True})
    with pytest.raises(ValueError, match=conflict):
        cfg.resolve(lambda: {}, lambda: True)
    with pytest.raises(ValueError, match=conflict):
        normalize_web_config({flag: '1', conflict: '1', 'nf4': '1' if nf4 else '0'})


@pytest.mark.parametrize('flag', ['low_vram', 'vae_on_cpu', 'frame_microbatch'])
@pytest.mark.parametrize('value', [0, 1, 'false', None])
def test_application_flags_require_real_booleans(flag, value):
    with pytest.raises(ValueError, match=f'{flag} must be a boolean'):
        InferenceConfig(**{flag: value}).validate()


def test_frame_microbatch_requires_explicit_low_vram_before_any_model_work():
    from seethrough.builders import build_layerdiff
    from seethrough.backend import execute
    with pytest.raises(ValueError, match='frame_microbatch requires low_vram=True'):
        InferenceConfig(frame_microbatch=True).resolve(lambda: {}, lambda: True)
    with pytest.raises(ValueError, match='frame_microbatch requires low_vram=True'):
        normalize_web_config({'frame_microbatch': '1'})
    pipe, moves = fake_pipe()
    with pytest.raises(ValueError, match='frame_microbatch requires low_vram=True'):
        placement.configure_pipeline(pipe, frame_microbatch=True)
    with pytest.raises(ValueError, match='frame_microbatch requires low_vram=True'):
        build_layerdiff('unused', frame_microbatch=True)
    with pytest.raises(ValueError, match='frame_microbatch requires low_vram=True'):
        list(execute(None, 'unused', 'unused', nf4=True, resolution=2048, export_size=0,
                     resolution_depth=768, steps=30, depth_steps=4, seed=0, frame_microbatch=True))
    assert moves == []


@pytest.mark.parametrize('depth,rec_depth,expected', [
    (None, 512, 512),    # omitted -> recommendation tier
    (None, None, 768),   # omitted, recommendation silent -> historical default
    (512, 768, 512),     # explicit user value always wins
    (-1, 512, -1),       # explicit canvas alignment wins
])
def test_resolution_depth_falls_back_to_recommendation(depth, rec_depth, expected):
    rec = {'nf4': True, 'resolution': 768, 'export_size': 1024}
    if rec_depth is not None:
        rec['resolution_depth'] = rec_depth
    resolved = InferenceConfig(nf4=None, resolution=None, export_size=None,
                               resolution_depth=depth).resolve(lambda: dict(rec), lambda: True)
    assert resolved.config.resolution_depth == expected
    assert InferenceConfig(nf4=False, resolution=768, export_size=1024,
                           resolution_depth=depth).resolve(lambda: pytest.fail('must not recommend'), lambda: True).config.resolution_depth == (
        768 if depth is None else depth)


def test_resolution_depth_none_validates_and_negative_one_stays():
    InferenceConfig(resolution_depth=None).validate()
    InferenceConfig(resolution_depth=-1).validate()
    with pytest.raises(ValueError, match='resolution_depth'):
        InferenceConfig(resolution_depth=0).validate()


def test_legacy_nf4_group_and_compile_policy_remains():
    resolved = InferenceConfig(nf4=True, compile=True, group_offload=True).resolve(
        lambda: {'resolution': 2048, 'export_size': 2048}, lambda: True)
    assert not resolved.config.compile and not resolved.config.group_offload
    assert len(resolved.notices) == 2


@pytest.mark.parametrize('options,match', [({'decode_batch': 2}, 'decode_batch=1'),
                                          ({'attention': 'sdpa_flash'}, "attention='auto'"),
                                          ({'attention': 'sage'}, "attention='auto'")])
def test_cpu_vae_requires_bounded_batch_and_cpu_attention(options, match):
    with pytest.raises(ValueError, match=match):
        InferenceConfig(vae_on_cpu=True, **options).validate()
    InferenceConfig(low_vram=True, **options).validate()


@pytest.mark.parametrize('value,expected', [('0', False), ('1', True), (None, False)])
def test_http_boolean_and_zero_semantics(value, expected):
    form = dict(seed='0', export_size='0', activation_chunk_size='0', vram_limit_gb='0')
    if value is not None:
        form.update(low_vram=value, vae_on_cpu=value, frame_microbatch=value)
    cfg = normalize_web_config(form)
    assert cfg['low_vram'] is expected and cfg['vae_on_cpu'] is expected
    assert cfg['frame_microbatch'] is expected
    assert all(cfg[name] == 0 for name in ('seed', 'export_size', 'activation_chunk_size', 'vram_limit_gb'))
    assert cfg['resolution'] == 2048 and cfg['steps'] == 30 and cfg['resolution_depth'] == 768
    with pytest.raises(ValueError, match='attention'):
        normalize_web_config({'vae_on_cpu': '1', 'attention': 'sdpa_flash'})


@pytest.mark.parametrize('form,expected', [
    ({}, {'lr_split': False, 'hair_split': False}),
    ({'lr_split': '1'}, {'lr_split': True, 'hair_split': False}),
    ({'hair_split': '1'}, {'lr_split': False, 'hair_split': True}),
    ({'tblr_split': '1'}, {'lr_split': True, 'hair_split': True}),
    ({'lr_split': '1', 'tblr_split': '0'}, {'lr_split': True, 'hair_split': False}),
])
def test_split_flags_are_independent_and_legacy_tblr_enables_both(form, expected):
    cfg = normalize_web_config(form)
    assert effective_split_flags(cfg) == expected
    assert effective_split_flags(InferenceConfig(**cfg)) == expected


@pytest.mark.parametrize('enabled', [False, True])
def test_mcp_shared_schema_and_boolean_submission(monkeypatch, tmp_path, enabled):
    from seethrough import mcp
    image = tmp_path / 'input.png'
    image.write_bytes(b'fake image; no network or inference')
    requests = []
    def urlopen(request, timeout):
        requests.append(request)
        return io.BytesIO(b'{"id":"job"}')
    monkeypatch.setattr(mcp.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(mcp, '_http', lambda *a, **k: pytest.fail('Unexpected recommendation request'))
    mcp.tool_submit({'images': [str(image)], 'nf4': False, 'low_vram': enabled,
                     'vae_on_cpu': enabled, 'frame_microbatch': enabled, 'seed': 0, 'vram_limit_gb': 0})
    body = requests[0].data.decode()
    for name in ('low_vram', 'vae_on_cpu', 'frame_microbatch'):
        assert SUBMIT_PARAMETER_SCHEMA[name]['type'] == 'boolean'
        assert mcp.TOOLS['submit'][2]['properties'][name] == SUBMIT_PARAMETER_SCHEMA[name]
        assert f'name="{name}"\r\n\r\n{int(enabled)}\r\n' in body
    for name in ('nf4', 'seed', 'vram_limit_gb'):
        assert f'name="{name}"\r\n\r\n0\r\n' in body


class RecordingModule(torch.nn.Module):
    def __init__(self, name, moves, child=False):
        super().__init__()
        self.name, self.moves = name, moves
        self.activation_chunk_size = 0
        self.dtype = torch.bfloat16
        self.quant_state = object() if name == 'unet' else None
        if child:
            self.child = RecordingModule('unet_child', moves)

    def to(self, *args, **kwargs):
        if self.name.startswith('unet'):
            assert 'dtype' not in kwargs, 'NF4 UNet must never receive a dtype cast'
        device = str(kwargs.get('device', args[0] if args else None))
        self.moves.append((self.name, device, kwargs.get('dtype')))
        self.dtype = kwargs.get('dtype', self.dtype)
        return self


def fake_pipe():
    moves = []
    return SimpleNamespace(unet=RecordingModule('unet', moves, child=True),
                           vae=RecordingModule('vae', moves),
                           trans_vae=RecordingModule('trans_vae', moves),
                           text_encoder=torch.nn.Identity(), text_encoder_2=torch.nn.Identity()), moves


def test_low_vram_propagates_and_resets_all_unet_descendants():
    pipe, moves = fake_pipe()
    placement.configure_pipeline(pipe, low_vram=True)
    assert all(module.low_vram is True for module in pipe.unet.modules())
    assert all(module.frame_microbatch is False for module in pipe.unet.modules())
    assert not hasattr(pipe.vae, 'low_vram') and not pipe.vae_on_cpu
    assert moves == []
    placement.configure_pipeline(pipe, low_vram=True, frame_microbatch=True)
    assert all(module.frame_microbatch is True for module in pipe.unet.modules())
    assert not hasattr(pipe.vae, 'frame_microbatch')
    placement.configure_pipeline(pipe)
    assert all(module.low_vram is False and module.frame_microbatch is False for module in pipe.unet.modules())


@pytest.mark.parametrize('phase', ['encode', 'denoise', 'decode'])
def test_cpu_vae_placement_uses_float32_without_casting_nf4(phase):
    pipe, moves = fake_pipe()
    quant_state = pipe.unet.quant_state
    placement.configure_pipeline(pipe, low_vram=True, vae_on_cpu=True)
    assert pipe.execution_device == torch.device('cuda') and pipe.component_offload
    placement.prepare_phase(pipe, phase)
    assert ('vae', 'cpu', torch.float32) in moves
    assert ('trans_vae', 'cpu', torch.float32) in moves
    assert not any(name in ('vae', 'trans_vae') and device != 'cpu' for name, device, _ in moves)
    assert ('unet', 'cuda' if phase == 'denoise' else 'cpu', None) in moves
    assert pipe.unet.quant_state is quant_state and pipe.unet.dtype == torch.bfloat16
    assert pipe.vae.dtype == pipe.trans_vae.dtype == torch.float32


@pytest.mark.parametrize('options', [{'compile_unet': True}, {'group_offload': True},
                                     {'component_offload': False}])
def test_direct_placement_and_builder_reject_conflicts_before_movement(options):
    from seethrough.builders import build_layerdiff
    pipe, moves = fake_pipe()
    with pytest.raises(ValueError, match='cannot be combined'):
        placement.configure_pipeline(pipe, low_vram=True, **options)
    with pytest.raises(ValueError, match='cannot be combined'):
        build_layerdiff('unused-model-directory', vae_on_cpu=True, **options)
    assert moves == []


@pytest.mark.parametrize('frame_microbatch', [False, True])
def test_layerdiff_builder_configures_before_phase_movement(monkeypatch, frame_microbatch):
    from seethrough import builders
    pipe, moves = fake_pipe()
    pipe.text_encoder = RecordingModule('text_encoder', moves)
    pipe.text_encoder_2 = RecordingModule('text_encoder_2', moves)
    pipe.cache_tag_embeds = lambda: None
    factory = SimpleNamespace(from_pretrained=lambda *a, **k: object())
    monkeypatch.setitem(sys.modules, 'diffusers', SimpleNamespace(DPMSolverMultistepScheduler=factory))
    monkeypatch.setitem(sys.modules, 'modules.layerdiffuse.vae', SimpleNamespace(TransparentVAE=factory))
    monkeypatch.setitem(sys.modules, 'modules.layerdiffuse.layerdiff3d', SimpleNamespace(UNetFrameConditionModel=factory))
    monkeypatch.setitem(sys.modules, 'modules.layerdiffuse.diffusers_kdiffusion_sdxl', SimpleNamespace(
        KDiffusionStableDiffusionXLPipeline=SimpleNamespace(from_pretrained=lambda *a, **k: pipe)))
    original_prepare = placement.prepare_phase
    def prepare(configured, phase):
        assert configured.vae_on_cpu and configured.unet.low_vram
        assert configured.unet.frame_microbatch is frame_microbatch
        original_prepare(configured, phase)
    monkeypatch.setattr(builders, 'prepare_phase', prepare)
    assert builders.build_layerdiff('fake', nf4=True, low_vram=True, vae_on_cpu=True,
                                    frame_microbatch=frame_microbatch) is pipe
    assert ('vae', 'cpu', torch.float32) in moves
    assert not any(name in ('vae', 'trans_vae') and device == 'cuda' for name, device, _ in moves)


def test_compatibility_adapter_forwards_flags(monkeypatch):
    from seethrough import compat
    engine = SimpleNamespace(build_layerdiff=lambda **kwargs: kwargs,
                             run_single_staged=lambda **kwargs: kwargs)
    monkeypatch.setattr(compat, '_DEFAULT_ENGINE', engine)
    built = compat.build_layerdiff('fake', low_vram=True, vae_on_cpu=True, frame_microbatch=True)
    run = compat.run_single_staged('image', 'out', nf4=True, resolution=2048, export_size=0,
        resolution_depth=768, steps=30, depth_steps=4, seed=0, low_vram=True, vae_on_cpu=True,
        frame_microbatch=True)
    assert built['low_vram'] and built['vae_on_cpu'] and run['low_vram'] and run['vae_on_cpu']
    assert built['frame_microbatch'] and run['frame_microbatch']


def test_backend_flags_cache_and_metadata_keep_marigold_unchanged(monkeypatch, tmp_path):
    from seethrough import backend as production
    from seethrough.engine import InferenceEngine
    configs, build_calls = [], []
    image = SimpleNamespace(shape=(8, 8, 4))
    replacements = dict(
        torch=SimpleNamespace(backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
            cudnn=SimpleNamespace(allow_tf32=False))),
        resolve_model_dir=lambda value: (str(tmp_path), 'test'),
        resolve_repo_dirs=lambda *args: (str(tmp_path), str(tmp_path)),
        np=SimpleNamespace(array=lambda value: image),
        Image=SimpleNamespace(open=lambda path: SimpleNamespace(convert=lambda mode: image)),
        seed_everything=lambda seed: None,
        configure_pipeline=lambda pipe, *args, **kwargs: configs.append((pipe.name, args, kwargs)),
        apply_attention_backend=lambda name: {'backend': name, 'used': 0, 'fallback': 0},
        run_layerdiff=lambda *args, **kwargs: ({}, image),
        export_resize=lambda layers, fullpage, size: (layers, fullpage),
        run_depth=lambda *args, **kwargs: ({}, {}, None),
        further_extract=lambda *args, **kwargs: {},
    )
    for name, value in replacements.items():
        monkeypatch.setattr(production, name, value)
    def build(name, **kwargs):
        build_calls.append((name, kwargs))
        return SimpleNamespace(name=name)
    engine = InferenceEngine(SimpleNamespace(
        build_layerdiff=lambda *a, **k: build('layerdiff', **k),
        build_marigold=lambda *a, **k: build('marigold', **k),
        ensure_on_gpu=lambda pipe: None, offload=lambda pipe: None, cleanup_memory=lambda: None))
    keys = []
    for low_vram, vae_on_cpu, frame_microbatch in ((False, False, False), (True, False, False),
                                                  (True, True, False), (True, True, True),
                                                  (False, False, False)):
        trace = SimpleNamespace(configuration={}, begin=lambda stage: None, mark=lambda stage: None,
                                peak_allocated=0)
        trace.report = lambda: {'configuration': trace.configuration.copy()}
        events = list(production.execute(engine, 'fake.png', str(tmp_path), nf4=True, resolution=2048,
            export_size=0, resolution_depth=768, steps=30, depth_steps=4, seed=0, save_to_psd=False,
            low_vram=low_vram, vae_on_cpu=vae_on_cpu, frame_microbatch=frame_microbatch, _memory_trace=trace))
        keys.append(engine._pipe_config)
        memory = events[-1][1]['memory']['configuration']
        assert memory['low_vram'] is low_vram and memory['vae_on_cpu'] is vae_on_cpu
        assert memory['frame_microbatch'] is frame_microbatch
        assert {key: memory[key] for key in ('seed', 'steps', 'depth_steps', 'resolution_depth')} == dict(
            seed=0, steps=30, depth_steps=4, resolution_depth=768)
    assert len(set(keys)) == 4 and keys[0] == keys[-1]
    assert len(build_calls) == 10  # Every mode switch rebuilds, including the return to normal mode.
    assert build_calls[2][1]['low_vram'] is True and build_calls[2][1]['vae_on_cpu'] is False
    assert build_calls[4][1]['vae_on_cpu'] is True and build_calls[4][1]['frame_microbatch'] is False
    assert build_calls[6][1]['frame_microbatch'] is True
    modes = [(False, False, False), (True, False, False), (True, True, False), (True, True, True), (False, False, False)]
    for _name, kwargs in build_calls:
        assert kwargs['component_offload'] is True
    for _mode, (_name, kwargs) in zip(modes, build_calls[1::2]):
        # Marigold builds (odd indices): the depth pipeline keeps its own accuracy
        # and placement policy; the low-VRAM switches stay LayerDiff-only because
        # CPU storage / CPU float32 VAE cost far more time than VRAM on the 23-frame
        # depth stage (~10x measured). Peak there is handled by boundary flush and
        # denoise frame-group chunking instead.
        assert not any(key in kwargs for key in ('low_vram', 'vae_on_cpu', 'frame_microbatch'))
    for name, args, kwargs in configs:
        if name == 'marigold':
            assert not kwargs
            assert args[1] is True


@pytest.mark.parametrize('frame_option', ['--frame_microbatch', '--frame-microbatch'])
def test_benchmark_flags_reach_engine_and_report(monkeypatch, tmp_path, frame_option):
    from tools.benchmark_memory import build_parser, run_benchmark
    image = tmp_path / 'image.png'
    image.write_bytes(b'fake image')
    calls = []
    class Engine:
        last_memory = {}
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def reset(self): pass
        def run_single_staged(self, *args, **kwargs):
            calls.append(kwargs)
            yield 'stage3', {'memory': {'peak_allocated_bytes': 0, 'peak_reserved_bytes': 0}}
    args = build_parser().parse_args(['--srcp', str(image), '--output', str(tmp_path / 'out'),
                                     '--low_vram', '--vae_on_cpu', frame_option, '--seed', '0', '--budget', '0'])
    assert run_benchmark(args, engine_factory=Engine) == 0
    assert calls[0]['low_vram'] and calls[0]['vae_on_cpu'] and calls[0]['frame_microbatch']
    assert calls[0]['seed'] == 0 and calls[0]['vram_limit_gb'] == 0
    report = json.loads((tmp_path / 'out' / 'benchmark.json').read_text())
    assert report['config']['low_vram'] and report['config']['vae_on_cpu'] and report['config']['frame_microbatch']
