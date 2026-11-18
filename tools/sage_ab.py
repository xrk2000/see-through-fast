"""Compare the official attention backends on the LayerDiff stage.

Run once with the default auto backend, then again with --sage (or --attention).
Import and --help need only Python's standard library; no inference runs at import.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('legacy_resolution', nargs='?', type=int, help='legacy positional resolution')
    parser.add_argument('--resolution', type=int, help='overrides the legacy positional resolution; default 1280')
    parser.add_argument('--img', '--srcp', dest='img', required=True)
    parser.add_argument('--model_dir', '--model-dir', dest='model_dir')
    parser.add_argument('--repo-dir', help='explicit local LayerDiff repository')
    parser.add_argument('--output', default='.', help='directory for previews and metrics')
    parser.add_argument('--sage', action='store_true', help='compatibility alias for --attention sage')
    parser.add_argument('--attention', default='auto', choices=('auto', 'sage', 'sdpa_flash', 'sdpa_cudnn', 'flash'))
    parser.add_argument('--nf4', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--budget', type=float, default=None, help='allocation budget in GiB; 0=unlimited')
    parser.add_argument('--activation-chunk-size', type=int, default=1024)
    parser.add_argument('--trace', action='store_true')
    return parser


def run_experiment(args):
    # Bootstrap must precede every import that can transitively import torch.
    from seethrough.runtime.bootstrap import configure_allocator
    configure_allocator()
    from seethrough.model_store import resolve_model_dir
    from seethrough.engine import InferenceEngine
    from seethrough.runtime.attention import apply_attention_backend
    from seethrough.runtime.budget import configure_memory_budget
    from seethrough.runtime.memory import MemoryTrace
    from seethrough.stages.layerdiff import run_layerdiff
    import numpy as np
    import torch
    from PIL import Image
    from utils.torch_utils import seed_everything

    budget = configure_memory_budget(args.budget)
    model_dir, origin = resolve_model_dir(args.model_dir)
    repo = Path(args.repo_dir) if args.repo_dir else Path(model_dir) / ('seethroughv0.0.2_layerdiff3d_nf4' if args.nf4 else 'seethroughv0.0.2_layerdiff3d')
    if not repo.is_dir():
        raise FileNotFoundError(f'Local LayerDiff repository not found: {repo}; use --repo-dir or --model-dir')
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    image = np.array(Image.open(args.img).convert('RGBA'))
    print(f'[ab] model directory: {model_dir} ({origin}); backend={args.attention}')
    records = []
    with InferenceEngine() as engine:
        pipe = engine.build_layerdiff(str(repo), nf4=args.nf4, activation_chunk_size=args.activation_chunk_size)
        pipe.decode_batch_size = 1
        # Use the application's single routing implementation and restore it even on error.
        stats = apply_attention_backend(args.attention)
        try:
            for index in range(args.repeat):
                seed_everything(args.seed)
                trace = MemoryTrace(enabled=args.trace)
                pipe.memory_trace = trace
                trace.configuration = {'attention': args.attention, 'nf4': args.nf4,
                                       'resolution': args.resolution, 'steps': args.steps,
                                       'seed': args.seed, 'budget': budget,
                                       'activation_chunk_size': args.activation_chunk_size}
                torch.cuda.synchronize()
                started = time.perf_counter()
                layers, fullpage = run_layerdiff(pipe, image, resolution=args.resolution,
                                                num_inference_steps=args.steps, seed=args.seed,
                                                disable_progressbar=False)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - started
                trace.mark('complete')
                canvas = np.zeros((*fullpage.shape[:2], 3), dtype=np.float32)
                alpha = np.zeros((*fullpage.shape[:2], 1), dtype=np.float32)
                for layer in layers.values():
                    a = layer[..., 3:].astype(np.float32) / 255
                    canvas = canvas * (1 - a) + layer[..., :3].astype(np.float32) * a
                    alpha = np.clip(alpha + a, 0, 1)
                preview = np.concatenate([canvas, alpha * 255], axis=2).clip(0, 255).astype(np.uint8)
                mode = 'base' if args.attention == 'auto' else args.attention
                suffix = '' if index == 0 else f'_run{index + 1}'
                preview_path = output / f'out_sage_{mode}_{args.resolution}{suffix}.png'
                Image.fromarray(preview).save(preview_path)
                record = {'backend_requested': args.attention, 'backend_stats': deepcopy(stats),
                          'resolution': args.resolution, 'steps': args.steps, 'seed': args.seed,
                          'repeat': index, 'seconds': seconds, 'layers': len(layers),
                          'preview': str(preview_path), 'memory': trace.report()}
                records.append(record)
                report = output / f'out_sage_{mode}_{args.resolution}.json'
                report.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
                print(f'[ab] backend={args.attention} run={index + 1} seconds={seconds:.2f} layers={len(layers)} preview={preview_path}')
        finally:
            pipe.memory_trace = None
            apply_attention_backend('auto')
    return 0


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.resolution is None:
        args.resolution = args.legacy_resolution if args.legacy_resolution is not None else 1280
    if min(args.resolution, args.steps, args.repeat) <= 0:
        parser.error('resolution, steps and repeat must be positive')
    if args.activation_chunk_size < 0:
        parser.error('activation-chunk-size must be nonnegative')
    if args.sage:
        if args.attention not in ('auto', 'sage'):
            parser.error('--sage cannot be combined with another explicit attention backend')
        args.attention = 'sage'
    if not Path(args.img).is_file():
        parser.error(f'input image does not exist: {args.img}')
    return run_experiment(args)


if __name__ == '__main__':
    raise SystemExit(main())
