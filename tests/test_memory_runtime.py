"""CPU regressions use imported production modules and an injected backend."""
from contextlib import nullcontext
import json
from types import SimpleNamespace
import pytest
import torch
from seethrough.runtime import memory, placement, attention
from seethrough.config import InferenceConfig
from seethrough.engine import InferenceEngine


def load_runtime_functions():
    return vars(attention)


@pytest.fixture
def cuda(monkeypatch):
    state = dict(allocated=10, reserved=20, peak_allocated=10, peak_reserved=20,
                 backend="native", resets=0, syncs=0)

    def reset():
        state["resets"] += 1
        state["peak_allocated"] = state["allocated"]
        state["peak_reserved"] = state["reserved"]

    def synchronize():
        state["syncs"] += 1

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda: {"inactive_split_bytes.all.current": 7})
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (500, 1000))
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: state["backend"])
    for function, key in (("memory_allocated", "allocated"), ("memory_reserved", "reserved"),
                          ("max_memory_allocated", "peak_allocated"), ("max_memory_reserved", "peak_reserved")):
        monkeypatch.setattr(torch.cuda, function, lambda key=key: state[key])
    return state


def test_stage_resets_preserve_whole_image_maximum(cuda):
    trace = memory.MemoryTrace(enabled=False)
    assert cuda["resets"] == 1
    cuda.update(peak_allocated=120, peak_reserved=200)
    trace.begin("encode")
    cuda.update(peak_allocated=80, peak_reserved=150)
    trace.mark("denoise")
    report = trace.report()
    assert report["peak_allocated_bytes"] == 120
    assert report["peak_reserved_bytes"] == 200
    assert [stage["stage"] for stage in report["stages"]] == ["prepare", "encode"]
    assert cuda["resets"] == 3
    assert cuda["syncs"] == 0
    trace.begin("denoise")
    assert cuda["resets"] == 3


@pytest.mark.parametrize("backend,has_inactive", [("native", True), ("cudaMallocAsync", False)])
def test_allocator_specific_stats(cuda, backend, has_inactive):
    cuda["backend"] = backend
    snapshot = memory.MemoryTrace().snapshot()
    assert snapshot["allocator"] == backend
    assert ("inactive_split_bytes" in snapshot) is has_inactive
    assert snapshot["driver_free_bytes"] == 500


def test_diagnostic_sync_only_on_successful_boundaries(cuda):
    trace = memory.MemoryTrace(enabled=True)
    trace.mark("encode")
    assert cuda["syncs"] == 1
    trace.mark(error=RuntimeError("broken context"))
    assert cuda["syncs"] == 1


class FakeModule:
    def __init__(self, name, moves):
        self.name = name
        self.moves = moves
        self.activation_chunk_size = 0
        self.is_loaded_in_4bit = True
        self.quant_state = object()

    def to(self, *args, **kwargs):
        assert len(args) == 1
        assert not kwargs, "Placement must never pass dtype for quantized components"
        self.moves.append((self.name, str(args[0])))
        return self

    def modules(self):
        yield self


def fake_pipe():
    moves = []
    pipe = SimpleNamespace(**{name: FakeModule(name, moves) for name in ("unet", "vae", "trans_vae")})
    pipe.text_encoder = torch.nn.Identity()
    pipe.text_encoder_2 = torch.nn.Identity()
    return pipe, moves


@pytest.mark.parametrize("phase,active", [("encode", {"vae"}), ("denoise", {"unet"}),
                                         ("decode", {"vae", "trans_vae"})])
def test_prepare_phase_releases_inactive_before_loading_and_preserves_nf4(phase, active):
    pipe, moves = fake_pipe()
    quant_states = {name: module.quant_state for name, module in placement.pipe_modules(pipe)}
    placement.configure_pipeline(pipe, activation_chunk_size=1024, component_offload=True)
    assert moves == []
    placement.prepare_phase(pipe, phase)
    first_upload = next(i for i, (_, device) in enumerate(moves) if device == "cuda")
    assert all(device == "cpu" for _, device in moves[:first_upload])
    assert all(device == "cuda" for _, device in moves[first_upload:])
    assert {name for name, device in moves if device == "cuda"} == active
    assert {name for name, device in moves if device == "cpu"} == {"unet", "vae", "trans_vae"} - active
    for name, module in placement.pipe_modules(pipe):
        assert module.quant_state is quant_states[name]
        assert module.is_loaded_in_4bit


def test_prepare_phase_returns_idle_segments_to_cuda_before_upload(monkeypatch):
    order = []
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: order.append(('clear',)))
    pipe, _moves = fake_pipe()
    for _name, module in placement.pipe_modules(pipe):
        original = module.to
        def make_wrapper(original):
            def wrapper(*args, **kwargs):
                order.append(('move', module.name, str(args[0] if args else kwargs.get('device'))))
                return original(*args, **kwargs)
            return wrapper
        module.to = make_wrapper(original)
    placement.configure_pipeline(pipe, activation_chunk_size=1024, component_offload=True)
    placement.prepare_phase(pipe, 'denoise')
    kinds = [event[0] for event in order]
    assert kinds.count('clear') == 1, 'exactly one allocator flush per phase boundary'
    clear_index = kinds.index('clear')
    assert set(event[2] for event in order[:clear_index] if event[0] == 'move') == {'cpu'}
    assert set(event[2] for event in order[clear_index + 1:] if event[0] == 'move') == {'cuda'}


def test_cpu_vae_pipe_keeps_vae_on_cpu_in_float32(monkeypatch):
    clears = []
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: clears.append(1))
    moves = []
    class CpuVae:
        dtype = torch.bfloat16
        def to(self, *args, **kwargs):
            moves.append(('vae', args[0] if args else kwargs.get('device'), kwargs.get('dtype')))
            self.dtype = kwargs.get('dtype', self.dtype)
            return self
    unet_moves = []
    pipe = SimpleNamespace(unet=FakeModule('unet', unet_moves), vae=CpuVae())
    pipe.text_encoder = torch.nn.Identity()
    pipe.text_encoder_2 = torch.nn.Identity()
    placement.configure_pipeline(pipe, activation_chunk_size=1024, component_offload=True, vae_on_cpu=True)
    assert pipe.vae_on_cpu and pipe.component_offload
    for phase in ('encode', 'denoise', 'decode'):
        placement.prepare_phase(pipe, phase)
    # The VAE never leaves the CPU; once cast, it is never re-cast.
    assert [device for _, device, _ in moves] == ['cpu', 'cpu', 'cpu']
    assert moves[0][2] == torch.float32 and moves[1][2] is None and moves[2][2] is None
    assert pipe.vae.dtype == torch.float32
    # The UNet is on the GPU only during denoising.
    assert unet_moves == [('unet', 'cpu'), ('unet', 'cuda'), ('unet', 'cpu')]
    assert clears == [1, 1, 1]


@pytest.mark.parametrize("compile_unet,group_offload", [(True, False), (False, True), (True, True)])
def test_compile_or_group_offload_disables_component_placement(compile_unet, group_offload):
    pipe, moves = fake_pipe()
    placement.configure_pipeline(pipe, 1024, True, compile_unet, group_offload)
    assert not pipe.component_offload
    assert pipe.unet.activation_chunk_size == (0 if compile_unet else 1024)
    before = list(moves)
    placement.prepare_phase(pipe, "denoise")
    assert moves == before
    if group_offload:
        assert moves == []
    else:
        assert moves == [("unet", "cuda"), ("vae", "cuda"), ("trans_vae", "cuda")]


@pytest.mark.parametrize("message", ["CUDA out of memory", "not supported: CUDA out of memory",
                                     "unsupported illegal memory access", "device-side assert triggered"])
def test_attention_memory_failures_cannot_fallback(message):
    runtime = load_runtime_functions()
    assert not runtime["_unsupported_attention"](RuntimeError(message))
    assert not runtime["_unsupported_attention"](torch.OutOfMemoryError("unsupported allocation"))


def test_attention_oom_propagates_without_second_kernel_call(monkeypatch):
    runtime = load_runtime_functions()
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", fail)
    monkeypatch.setattr(torch.nn.attention, "sdpa_kernel", lambda backend: nullcontext())
    stats = runtime["apply_attention_backend"]("sdpa_flash")
    try:
        with pytest.raises(torch.OutOfMemoryError):
            torch.nn.functional.scaled_dot_product_attention(None, None, None)
        assert len(calls) == 1
        assert stats["fallback"] == 0
    finally:
        runtime["apply_attention_backend"]("auto")
    assert torch.nn.functional.scaled_dot_product_attention is fail


def test_unsupported_attention_records_reason_and_falls_back_once(monkeypatch):
    runtime = load_runtime_functions()
    calls = []

    def unavailable_then_success(query, *args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("No available kernel")
        return query

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", unavailable_then_success)
    monkeypatch.setattr(torch.nn.attention, "sdpa_kernel", lambda backend: nullcontext())
    stats = runtime["apply_attention_backend"]("sdpa_flash")
    query = torch.zeros(1, 1, 2, 4)  # CPU tensor only.
    try:
        actual = torch.nn.functional.scaled_dot_product_attention(query, query, query)
        assert actual is query
        assert len(calls) == 2
        assert stats["fallback"] == 1
        assert stats["reasons"] == {"No available kernel": 1}
    finally:
        runtime["apply_attention_backend"]("auto")



class FakeBackend:
    def __init__(self, execute):
        self.execute = execute
        self.restored = 0
        self.cleared = 0

    make_trace = staticmethod(memory.MemoryTrace)

    def resolve(self, cfg, trace):
        trace.configuration = cfg.as_dict()
        return cfg.resolve(lambda: {'nf4': False, 'resolution': 128, 'export_size': 128}, lambda: True)

    def restore_attention(self):
        self.restored += 1

    def cleanup_memory(self):
        self.cleared += 1

    def diagnose_error(self, error):
        pass


def test_generator_close_clears_cached_pipelines_and_restores_attention(cuda, tmp_path):
    def execute(engine, srcp, out_dir, **kwargs):
        engine._pipes['layerdiff'] = SimpleNamespace(step_callback=None)
        engine._pipe_config = ('cached',)
        yield 'started', None
    backend = FakeBackend(execute)
    engine = InferenceEngine(backend)
    generator = engine.run_single_staged('image.png', tmp_path)
    next(generator)
    generator.close()
    assert all(value is None for value in engine._pipes.values())
    assert engine._pipe_config is None
    assert backend.restored == 1
    assert (tmp_path / 'image_memory.json').exists()


def test_generator_close_records_pending_stage_peak(cuda, tmp_path):
    def execute(*args, **kwargs):
        cuda.update(peak_allocated=123, peak_reserved=234)
        yield 'started', None
    engine = InferenceEngine(FakeBackend(execute))
    generator = engine.run_single_staged('image.png', tmp_path)
    next(generator)
    generator.close()
    report = json.loads((tmp_path / 'image_memory.json').read_text())
    assert report['peak_allocated_bytes'] == 123
    assert report['peak_reserved_bytes'] == 234
    assert report['stages'][-1]['error'] == 'cancelled'


def mock_staged_dependencies(monkeypatch, tmp_path):
    from seethrough import backend as production
    counts = {'layerdiff': 0, 'marigold': 0, 'cache_clears': 0}
    def build(name):
        def inner(*args, **kwargs):
            counts[name] += 1
            return SimpleNamespace()
        return inner
    def clear_cache():
        counts['cache_clears'] += 1
    monkeypatch.setattr(torch.cuda, 'empty_cache', clear_cache)
    monkeypatch.setattr(torch.backends.cuda.matmul, 'allow_tf32', torch.backends.cuda.matmul.allow_tf32)
    monkeypatch.setattr(torch.backends.cudnn, 'allow_tf32', torch.backends.cudnn.allow_tf32)
    image = SimpleNamespace(shape=(8, 8, 4))
    replacements = dict(
        resolve_model_dir=lambda value: (str(tmp_path), 'test'),
        resolve_repo_dirs=lambda *args: (str(tmp_path), str(tmp_path)),
        np=SimpleNamespace(array=lambda value: image),
        Image=SimpleNamespace(open=lambda path: SimpleNamespace(convert=lambda mode: image)),
        seed_everything=lambda seed: None,
        configure_pipeline=lambda *args, **kwargs: None,
        configure_memory_budget=lambda limit_gb=None: None,
        apply_attention_backend=lambda name: {'backend': name, 'used': 0, 'fallback': 0, 'reasons': {}},
        run_layerdiff=lambda *args, **kwargs: ({}, image),
        export_resize=lambda layers, fullpage, size: (layers, fullpage),
        run_depth=lambda *args, **kwargs: ({}, {}, None),
        further_extract=lambda *args, **kwargs: {},
    )
    for name, value in replacements.items():
        monkeypatch.setattr(production, name, value)
    backend = production.Backend()
    monkeypatch.setattr(backend, 'build_layerdiff', build('layerdiff'))
    monkeypatch.setattr(backend, 'build_marigold', build('marigold'))
    monkeypatch.setattr(backend, 'diagnose_error', lambda error: None)
    return InferenceEngine(backend), counts, production


def run_mock_image(engine, path, **kwargs):
    config = dict(nf4=False, resolution=128, export_size=128, resolution_depth=128,
                  steps=1, depth_steps=1, seed=0, save_to_psd=False)
    config.update(kwargs)
    return list(engine.run_single_staged('image.png', path, **config))


def test_disk_report_keeps_same_configuration_as_final_payload(cuda, monkeypatch, tmp_path):
    engine, _, _ = mock_staged_dependencies(monkeypatch, tmp_path)
    events = run_mock_image(engine, tmp_path)
    payload = events[-1][1]
    disk = json.loads((tmp_path / 'image_memory.json').read_text())
    assert disk['configuration'] == payload['memory']['configuration']
    assert disk == engine.last_memory
    assert disk['configuration']['activation_chunk_size'] == 1024
    assert all(p.step_callback is None for p in engine._pipes.values())


def test_switching_stage_offload_rebuilds_both_cached_pipelines(cuda, monkeypatch, tmp_path):
    engine, counts, _ = mock_staged_dependencies(monkeypatch, tmp_path)
    run_mock_image(engine, tmp_path, no_stage_offload=True)
    run_mock_image(engine, tmp_path, no_stage_offload=True)
    assert counts['layerdiff'] == counts['marigold'] == 1
    run_mock_image(engine, tmp_path, no_stage_offload=False)
    assert counts['layerdiff'] == counts['marigold'] == 2
    assert counts['cache_clears'] > 0


def test_original_error_survives_diagnostic_failure_and_clears_cache(cuda, monkeypatch, tmp_path):
    def execute(engine, *args, **kwargs):
        engine._pipes['layerdiff'] = SimpleNamespace()
        raise torch.OutOfMemoryError('original allocation failed')
        yield
    backend = FakeBackend(execute)
    monkeypatch.setattr(backend, 'diagnose_error', lambda error: (_ for _ in ()).throw(RuntimeError('diagnostics failed')))
    engine = InferenceEngine(backend)
    with pytest.raises(torch.OutOfMemoryError, match='original allocation failed'):
        list(engine.run_single_staged('image.png', tmp_path))
    assert all(value is None for value in engine._pipes.values())
    assert backend.restored == 1
    assert (tmp_path / 'image_memory.json').exists()


@pytest.mark.parametrize('requested', [None, 0, 10.5])
def test_staged_reports_budget_before_model_oom(cuda, monkeypatch, tmp_path, requested):
    engine, _, production = mock_staged_dependencies(monkeypatch, tmp_path)
    report = {'requested_gb': requested, 'limit_gb': 10.5}
    calls = []
    def configure(value):
        calls.append(value)
        return report
    def fail(*args, **kwargs):
        raise torch.OutOfMemoryError('model build exceeds budget')
    monkeypatch.setattr(production, 'configure_memory_budget', configure)
    monkeypatch.setattr(engine.backend, 'build_layerdiff', fail)
    with pytest.raises(torch.OutOfMemoryError, match='exceeds budget'):
        run_mock_image(engine, tmp_path, vram_limit_gb=requested)
    assert calls == [requested]
    disk = json.loads((tmp_path / 'image_memory.json').read_text())
    assert disk['configuration']['budget'] == report
    assert disk['configuration']['vram_limit_gb'] == requested
    assert disk['configuration']['resolution'] == 128


def test_engines_keep_separate_pipeline_and_result_state(cuda, monkeypatch, tmp_path):
    a, _, _ = mock_staged_dependencies(monkeypatch, tmp_path)
    b, _, _ = mock_staged_dependencies(monkeypatch, tmp_path)
    run_mock_image(a, tmp_path / 'a')
    assert b.last_memory is None and all(value is None for value in b._pipes.values())
    b.reset()
    assert a.last_memory is not None and a._pipes['layerdiff'] is not None


def test_context_manager_closes_owned_resources_without_masking_error(cuda):
    backend = FakeBackend(lambda *args, **kwargs: iter(()))
    engine = InferenceEngine(backend)
    with pytest.raises(ValueError, match='original'):
        with engine:
            engine._pipes['layerdiff'] = SimpleNamespace()
            raise ValueError('original')
    assert backend.cleared == 1
    assert all(value is None for value in engine._pipes.values())


@pytest.mark.parametrize('message', ['CUDA error: illegal memory access', 'CUDA error: unknown error'])
def test_fatal_context_blocks_engine_reuse_and_cuda_cleanup(cuda, tmp_path, message):
    calls = []
    def execute(*args, **kwargs):
        calls.append(1)
        raise RuntimeError(message)
        yield
    backend = FakeBackend(execute)
    engine = InferenceEngine(backend)
    with pytest.raises(RuntimeError, match='CUDA'):
        list(engine.run_single_staged('image.png', tmp_path))
    assert engine.broken
    engine.reset()
    with pytest.raises(RuntimeError, match='restart'):
        list(engine.run_single_staged('image.png', tmp_path))
    engine.close()
    assert calls == [1] and backend.cleared == 0


def test_benchmark_continue_option_stops_on_fatal_device_error(tmp_path):
    from tools.benchmark_memory import build_parser, run_benchmark
    image = tmp_path / 'input.png'
    image.write_bytes(b'fake input; injected engine does not decode it')
    calls = []
    class Engine:
        last_memory = {'peak_allocated_bytes': 10, 'peak_reserved_bytes': 20}
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def reset(self): pass
        def run_single_staged(self, *args, **kwargs):
            calls.append(1)
            raise RuntimeError('CUDA error: illegal memory access')
            yield
    args = build_parser().parse_args(['--srcp', str(image), '--output', str(tmp_path/'out'),
                                     '--resolution', '128', '256', '--continue-on-error'])
    assert run_benchmark(args, engine_factory=Engine) == 1
    assert calls == [1]
    report = json.loads((tmp_path/'out'/'benchmark.json').read_text())
    assert report['cases'][0]['fatal'] is True
