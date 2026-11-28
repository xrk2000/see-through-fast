"""Reproducible, serial inference benchmark using the public application engine.

Importing this module is standard-library-only. GPU dependencies are loaded only
when run_benchmark() is called without an injected engine factory.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'}
from seethrough.errors import is_fatal_cuda_error


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return result


def nonnegative_int(value):
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError('must be a nonnegative integer')
    return result


def budget_value(value):
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError('budget must be finite and nonnegative (GiB)')
    return result


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--srcp', nargs='+', required=True, help='input images or directories; sorted within each directory')
    parser.add_argument('--output', required=True, help='benchmark output directory')
    parser.add_argument('--model_dir', '--model-dir', dest='model_dir', help='model root; omitted uses the application resolution chain')
    parser.add_argument('--resolution', nargs='+', type=positive_int, default=[1536], help='one or more inference resolutions, in execution order')
    parser.add_argument('--steps', type=positive_int, default=30)
    parser.add_argument('--depth-steps', type=positive_int, default=4)
    parser.add_argument('--resolution-depth', type=positive_int, default=768)
    parser.add_argument('--export-size', type=nonnegative_int, default=2048)
    parser.add_argument('--budget', '--vram-limit-gb', dest='budget', type=budget_value, default=None,
                        help='PyTorch allocation budget in GiB; omitted=application default, 0=unlimited')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--nf4', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--low_vram', '--low-vram', action='store_true', help='reduce LayerDiff activation memory')
    parser.add_argument('--frame_microbatch', '--frame-microbatch', action='store_true', help='process frames separately; requires --low_vram and may slightly change output')
    parser.add_argument('--vae_on_cpu', '--vae-on-cpu', action='store_true', help='run LayerDiff VAEs on CPU in float32 (requires --attention auto)')
    parser.add_argument('--activation-chunk-size', type=nonnegative_int, default=1024)
    parser.add_argument('--attention', default='auto', choices=('auto', 'sdpa_flash', 'sdpa_cudnn', 'sage', 'flash'))
    parser.add_argument('--repeat', type=positive_int, default=1, help='repeat all inputs/resolutions within the same engine')
    parser.add_argument('--save-psd', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--trace', action='store_true', help='print detailed memory diagnostics')
    parser.add_argument('--continue-on-error', action='store_true', help='record a failure, reset the engine, then try subsequent cases')
    return parser


def expand_inputs(values):
    images = []
    for value in values:
        path = Path(value).expanduser().resolve()
        if path.is_dir():
            found = sorted((p for p in path.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
                           key=lambda item: str(item).casefold())
            if not found:
                raise ValueError(f'No supported images in {path}')
            images.extend(found)
        elif path.is_file():
            images.append(path)
        else:
            raise FileNotFoundError(path)
    return images


def _engine_factory():
    from seethrough.runtime.bootstrap import configure_allocator
    configure_allocator()
    from seethrough.engine import InferenceEngine
    return InferenceEngine()


def run_benchmark(args, engine_factory=None):
    """Run serially with one owned engine. Fake engines support CPU integration tests."""
    images = expand_inputs(args.srcp)
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / 'benchmark.json'
    report = {'started_utc': datetime.now(timezone.utc).isoformat(),
              'environment': {'python': platform.python_version(), 'platform': platform.platform()},
              'config': vars(args).copy(), 'cases': []}
    factory = engine_factory or _engine_factory
    failed = False
    batch_start = time.perf_counter()

    def save():
        report['total_seconds'] = round(time.perf_counter() - batch_start, 4)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    with factory() as engine:
        for repeat in range(args.repeat):
            for image in images:
                for resolution in args.resolution:
                    index = len(report['cases'])
                    case_dir = output / f'{index:03d}_{image.stem}_{resolution}'
                    record = {'src': str(image), 'resolution': resolution, 'repeat': repeat,
                              'steps': args.steps, 'output': str(case_dir), 'ok': False}
                    started = time.perf_counter()
                    completed = False
                    try:
                        # The engine owns stage resets and aggregates complete-image peaks.
                        with closing(engine.run_single_staged(
                            str(image), str(case_dir), nf4=args.nf4, resolution=resolution,
                            low_vram=args.low_vram, vae_on_cpu=args.vae_on_cpu,
                            frame_microbatch=args.frame_microbatch,
                            export_size=args.export_size, resolution_depth=args.resolution_depth,
                            steps=args.steps, depth_steps=args.depth_steps, seed=args.seed,
                            model_dir=args.model_dir, attention=args.attention,
                            activation_chunk_size=args.activation_chunk_size, vram_trace=args.trace,
                            vram_limit_gb=args.budget, save_to_psd=args.save_psd,
                        )) as events:
                            for event, payload in events:
                                if event == 'stage3':
                                    completed = True
                                    record.update(parts=payload.get('parts'), psd=payload.get('psd'),
                                                  memory=payload.get('memory'))
                        if not completed:
                            raise RuntimeError('Inference ended without the completion event')
                        record['ok'] = True
                        record['memory'] = record.get('memory') or engine.last_memory
                    except Exception as error:
                        failed = True
                        record.update(error=f'{type(error).__name__}: {error}', memory=engine.last_memory,
                                      fatal=is_fatal_cuda_error(error))
                        engine.reset()
                    finally:
                        record['seconds'] = round(time.perf_counter() - started, 4)
                        memory = record.get('memory') or {}
                        record['peak_allocated_bytes'] = memory.get('peak_allocated_bytes')
                        record['peak_reserved_bytes'] = memory.get('peak_reserved_bytes')
                        report['cases'].append(record)
                        save()
                    print(json.dumps({key: value for key, value in record.items() if key != 'memory'}, ensure_ascii=False), flush=True)
                    if not record['ok'] and (record.get('fatal') or not args.continue_on_error):
                        return 1
    save()
    print(f'[benchmark] {report_path}')
    return int(failed)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run_benchmark(args)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    raise SystemExit(main())
