# Application architecture

The application lives in `seethrough/`. Root scripts remain compatibility entry points, while the existing model packages retain their checkpoint-compatible import paths. This refactor changes ownership and dependencies; it does not change the model architecture, denoising equations or output layer conventions.

## Layers and ownership

| Layer | Modules | Responsibility |
|---|---|---|
| Configuration and contracts | `seethrough.config`, `seethrough.events`, `seethrough.errors` | Standard-library configuration validation, shared submit-field JSON Schema, typed events and CUDA failure classification |
| Model locations | `seethrough.model_store` | Model-directory precedence, repository selection and explicit download-time imports |
| Application engine | `seethrough.engine.InferenceEngine` | Owns pipeline caches, effective configuration and the last memory report; serializes inference and guarantees generator finalization |
| GPU backend and stages | `seethrough.backend`, `seethrough.stages.*` | Deferred GPU imports, model construction, layer generation, depth inference and PSD assembly |
| Runtime policy | `seethrough.runtime.*` | Allocator bootstrap, allocation budgets, component placement, attention routing and memory tracing |
| CLI adapter | `seethrough.cli` | Argument parsing, logging, batch input handling and compatibility output |
| Web adapter | `seethrough.web` | Flask app factory, one job manager/worker, HTTP routes, artifacts, templates and static assets |
| MCP adapter | `seethrough.mcp` | Standard-library stdio JSON-RPC and HTTP client; owns no models or CUDA state |
| Development tools | `tools.benchmark_memory`, `tools.sage_ab` | Reproducible measurements through public engine/runtime APIs |

```mermaid
flowchart TD
    CLI[CLI] --> Engine[InferenceEngine]
    Web[Flask routes and JobManager] --> Engine
    MCP[stdlib MCP adapter] -->|HTTP| Web
    Bench[Benchmark tools] --> Engine
    Config[Configuration and event contracts] --> CLI
    Config --> Web
    Config --> MCP
    Engine --> Backend[Backend and inference stages]
    Backend --> Runtime[Runtime memory and attention policies]
    Backend --> Models[Legacy model packages]
```

`InferenceEngine.run()` accepts `InferenceConfig` and yields `InferenceEvent`. The compatibility `run_single_staged()` yields the existing `(kind, payload)` tuples. Progress callbacks receive `ProgressEvent` with stage/substage and current/total counts; consumers should use these events rather than parsing progress-bar text.

Use one engine for a batch, and close it explicitly:

```python
from contextlib import closing
from seethrough.runtime.bootstrap import configure_allocator
configure_allocator()

from seethrough.config import InferenceConfig
from seethrough.engine import InferenceEngine

config = InferenceConfig(nf4=True, resolution=1536, export_size=2048)
with InferenceEngine() as engine:
    with closing(engine.run("input.png", "output", config)) as events:
        for event in events:
            if event.kind == "stage3":
                print(event.payload["psd"])
```

Closing a partially consumed generator is necessary: it unwinds the execution lock, releases job callbacks and preserves cancellation diagnostics. Keeping an abandoned generator alive can otherwise keep its Python frames and intermediate arrays alive.

## Legacy model packages

`modules/`, `annotators/` and `utils/` remain importable namespaces. They contain the model definitions, transparent VAE, Marigold pipeline and image/PSD utilities used by stored checkpoints. They are included in the wheel, rather than copied into `seethrough` or renamed as part of this structural change.

Compatibility launchers such as `run_infer.py`, `webui.py`, `mcp_server.py` and `sage_ab.py` delegate to the application package. MCP functions are re-exported for callers of the old entry point, but their globals live only in `seethrough.mcp`. Tests and embedding applications must patch the canonical module, not assign a second `BASE` or `_http` in the root launcher.

## Import and startup boundaries

Importing the package, configuration, events, model-location helpers, engine, MCP adapter or development tools does not load torch, numpy, model weights or SageAttention. Constructing an engine also defers its GPU backend. The Web adapter needs the optional Flask dependency, but importing/constructing the app does not start a worker or run inference. Worker startup belongs to the server entry point.

GPU entry points follow this order:

1. Parse arguments and handle `--help` without importing GPU dependencies.
2. Call `seethrough.runtime.bootstrap.configure_allocator()` before importing torch or any module that can import it transitively.
3. Import the backend and configure the effective allocation budget.
4. Build and execute through the owned engine.
5. Restore attention routing and release resources on normal completion, error or generator closure.

The Windows allocator default only applies when neither PyTorch allocator environment variable is already present and torch has not been imported. Explicit settings retain priority. An embedding application that imported torch first must set its own allocator environment before process startup; changing an environment variable after CUDA initialization is not a reliable reconfiguration mechanism.

The MCP process never calls bootstrap or initializes CUDA. It uses `Path(__file__).resolve().parents[1]` as its project root; automatic WebUI startup uses an absolute root-launcher path. Importing MCP and handling `initialize`, `ping` or `tools/list` does not send HTTP requests or start a service. Real `tools/call` requests retain the existing WebUI availability/autostart behavior.

## Single-GPU execution

A WebUI owns one job manager and executes queued inference serially. The engine also guards process-wide inference execution because CUDA and optional attention routing are shared process resources. This does not coordinate separate Python processes: do not run a CLI benchmark alongside an active GPU WebUI task.

An ordinary OOM should invalidate incomplete model caches, preserve the diagnostic report, and allow a later job to build again. A damaged CUDA context (illegal memory access, device assertion and similar errors) requires worker/process restart; repeated retries in that context are not a recovery strategy.

## CPU tests

Tests exercise real modules with injected boundaries, rather than extracting function bodies from their source text. Examples:

- Instantiate `InferenceEngine(backend=fake_backend)` to test real cache ownership, cancellation and event finalization without model dependencies.
- Construct the real Flask app with a fake manager/engine to test routes, validation and job state without a GPU or listening socket.
- Patch `seethrough.mcp._http`, `urllib.request.urlopen` and `subprocess.Popen` to inspect real protocol and multipart behavior without networking or launching a server.
- Pass `engine_factory` to `tools.benchmark_memory.run_benchmark()` to test the real batch loop, reports and cleanup with a fake engine.

```console
python -m pytest
python -m unittest discover -s tests -p test_mcp.py -v
python -m unittest discover -s tests -p test_import_boundaries.py -v
```

`test_import_boundaries` starts fresh `python -S` subprocesses, so a prior pytest import of torch cannot mask dependency leaks. It checks standard-library imports, actual MCP stdio control messages, and both tool `--help` commands. There are no real HTTP calls, GPU runs or package installations in these tests. The broader suite includes low-level torch tests and Web tests, so install its development/Web dependencies in the chosen test environment.

## Reproducible benchmarks

The benchmark tool contains no machine-specific model or image paths. It uses one engine for all inputs, resolutions and repeats, records the engine's complete-image memory summary (not a CUDA counter reset by a later stage), and writes `benchmark.json` after every case.

```console
python tools/benchmark_memory.py --srcp images/first.png images/second.png --output output_bench/repro --model_dir models/SeeThrough --resolution 1536 1792 1536 --steps 30 --budget 14 --seed 42 --nf4 --trace
```

Directory inputs are expanded deterministically. `--repeat 3` measures repeated batches in the same process. Each case has its own output directory. Failures are recorded before the default fail-fast return; `--continue-on-error` resets the engine before the next case and the overall exit code remains nonzero if any case failed. `--budget 0` and `--activation-chunk-size 0` are preserved as explicit values.

Attention A/B runs use the official runtime routing rather than a second monkeypatch implementation:

```console
python tools/sage_ab.py --img images/first.png --model_dir models/SeeThrough --resolution 1536 --steps 30 --seed 42 --output output_bench/attention_auto
python tools/sage_ab.py --img images/first.png --model_dir models/SeeThrough --resolution 1536 --steps 30 --seed 42 --sage --output output_bench/attention_sage
python sage_ab.py 1536 --img images/first.png --sage --output output_bench/legacy_sage
```

The Sage tool benchmarks only LayerDiff, uses local repositories, and writes a composited preview plus per-run JSON. It routes through `InferenceEngine.build_layerdiff`, `seethrough.stages.layerdiff.run_layerdiff` and `seethrough.runtime.attention.apply_attention_backend`; attention is restored in a `finally` block. Missing SageAttention does not break import or `--help`; actual inference follows the runtime's documented fallback/error behavior.

Compare equal input, seed, model precision, resolution, step count and allocator settings. Record cold versus warm runs separately. Allocation limits on a larger GPU do not simulate the compute speed, driver behavior or all memory consumers of a physically smaller GPU. Short runs are useful smoke tests, but full denoising runs are needed to reveal later-step allocator fragmentation.

## Packaging and environment constraints

`pyproject.toml` exposes CLI, Web, MCP and tool entry points. `web`, `nf4` and `dev` are optional dependency groups. Model/output directories, historical WebUI runs and tests are excluded from package discovery; Web templates/static files are package data. The existing requirements file remains a compatible setup path.

`constraints/windows-cu130.txt` is a measured Windows x86_64 / Python 3.12 / CUDA 13.0 reference, not a universal lock. It pins only verified versions. Install the matching PyTorch wheel from its original CUDA index first, then apply constraints to the application dependencies. These files declare reproducible setup instructions; importing the application never installs or upgrades an environment.
