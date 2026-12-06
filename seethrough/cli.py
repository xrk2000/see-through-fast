"""CLI adapter. Argument help and module import do not load GPU dependencies."""
import argparse
from contextlib import closing
import json
import logging
import os
import os.path as osp
import sys
import time

from .config import InferenceConfig
from .model_store import MODEL_SOURCES, resolve_model_dir, resolve_repo_dirs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='See-through pure inference (optimized)')
    parser.add_argument('--srcp', type=str, required=True, help='input image or directory')
    parser.add_argument('--output', type=str, default='output', help='output directory')
    parser.add_argument('--model_dir', type=str, default=None,
                        help='模型根目录(含 seethrough 各仓库);默认:环境变量 SEETHROUGH_MODEL_DIR > 项目内 models/SeeThrough,缺失自动下载')
    parser.add_argument('--model_source', type=str, default=None, choices=list(MODEL_SOURCES),
                        help='自动下载模型源:auto=先 HF 失败换 ModelScope(默认)/ hf(HF_ENDPOINT 可设镜像)/ modelscope;默认取环境变量 SEETHROUGH_MODEL_SOURCE')
    parser.add_argument('--bf16', action='store_true',
                        help='强制 bf16 完整模型(默认按显存自动;与 --nf4 互斥)')
    parser.add_argument('--json', action='store_true',
                        help='整批完成后写 <output>/results.json(机器可读:配置、每图产物路径、耗时与峰值显存),并打印 [json] 路径行')
    parser.add_argument('--layerdiff_dir', type=str, default=None, help='override layerdiff repo dir')
    parser.add_argument('--depth_dir', type=str, default=None, help='override marigold repo dir')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resolution', type=int, default=None, help='layerdiff inference resolution;默认按显存自动(1280/2048)')
    parser.add_argument('--export_size', type=int, default=None, help='导出 PSD 画布(Live2D:1024/2048,支持到 8192;8192 需大内存);0=同推理分辨率;默认按显存自动')
    parser.add_argument('--resolution_depth', type=int, default=None,
                        help='depth model resolution;默认按显存自动(≥8GB 取 768,<8GB 取 512),-1 对齐画布')
    parser.add_argument('--steps', type=int, default=30, help='layerdiff denoising steps')
    parser.add_argument('--depth_steps', type=int, default=-1, help='depth denoising steps, -1 = model default (4)')
    parser.add_argument('--save_to_psd', action='store_true')
    parser.add_argument('--tblr_split', action='store_true', help='兼容开关: 同时开启左/右拆分与头发前后拆分(等价 --lr_split --hair_split)')
    parser.add_argument('--lr_split', action='store_true', help='左/右拆分(手臂/腿/鞋/眼睛/眉毛/耳朵, 默认关闭)')
    parser.add_argument('--hair_split', action='store_true', help='头发前后拆分(LaMa 补全, 默认关闭)')
    parser.add_argument('--upscaler', nargs='?', const='cugan', default='off',
                        choices=('off', 'cugan', 'seedvr2'),
                        help='导出超分: 裸 --upscaler 等价 --upscaler=cugan(Real-CUGAN 保守 4x, 权重: 选项 5); '
                             '--upscaler seedvr2=SeedVR2-3B(权重: 选项 6/7); 默认关闭')
    parser.add_argument('--save_intermediates', action='store_true', help='keep intermediate layer/depth PNGs')
    parser.add_argument('--nf4', action=argparse.BooleanOptionalAction, default=None,
                        help='use NF4 quantized model repos (--nf4 / --no-nf4);默认按显存自动')
    parser.add_argument('--low_vram', action='store_true', help='reduce LayerDiff activation memory; requires stage offload')
    parser.add_argument('--frame_microbatch', action='store_true', help='process LayerDiff frames separately; requires --low_vram')
    parser.add_argument('--vae_on_cpu', action='store_true', help='run LayerDiff VAE encode/decode on CPU in float32 (slower; requires --decode_batch 1 and --attention auto)')
    parser.add_argument('--decode_batch', type=int, default=1, help='transparent-VAE decode frames per chunk (1 = per-frame, fastest & lowest peak in bf16; higher can help at low resolution)')
    parser.add_argument('--activation_chunk_size', type=int, default=1024, help='inference activation chunk bound; 0 disables, default 1024')
    parser.add_argument('--vram_trace', action='store_true', help='print per-stage peak VRAM after each pipeline stage')
    parser.add_argument('--vram_limit_gb', type=float, default=None,
                        help='本进程显存预算(GiB);默认 Windows 为总显存的90%%，其他系统保持现有设置；0 取消限制，超出预算报 CUDA OOM')
    parser.add_argument('--group_offload', action='store_true', help='stream UNet blocks to GPU on demand')
    parser.add_argument('--group_offload_blocks', type=int, default=1, help='blocks per group for group offload (bigger = faster, more VRAM)')
    parser.add_argument('--no_stage_offload', action='store_true', help='keep both pipelines on GPU between stages (better for batches)')
    parser.add_argument('--compile', action='store_true', help='torch.compile both UNets (slow warmup on first image)')
    parser.add_argument('--attention', type=str, default='auto',
                        choices=['auto', 'sdpa_flash', 'sdpa_cudnn', 'sage', 'flash'],
                        help='attention backend: auto=SDPA 自动调度(默认,内置 flash/cuDNN kernel);'
                             'sdpa_flash/sdpa_cudnn=强制单一 SDPA 后端;sage=SageAttention INT8;flash=FlashAttention(需装包)')
    parser.add_argument('--disable_progressbar', action='store_true')
    return parser.parse_args(argv)



def main(argv=None):
    from .runtime.bootstrap import configure_allocator
    configure_allocator()
    args = parse_args(argv)
    if args.nf4 and args.bf16:
        sys.exit('错误:--nf4 与 --bf16 互斥')
    if args.bf16:
        args.nf4 = False
    logger = logging.getLogger('seethrough')
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter('%(message)s'))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    from .engine import InferenceEngine
    from utils.io_utils import find_all_imgs
    from tqdm import tqdm
    images = find_all_imgs(args.srcp, abs_path=True) if osp.isdir(args.srcp) else [args.srcp]
    names = ('nf4', 'low_vram', 'vae_on_cpu', 'frame_microbatch', 'resolution', 'export_size', 'resolution_depth', 'steps', 'depth_steps',
             'seed', 'tblr_split', 'lr_split', 'hair_split', 'upscaler', 'decode_batch', 'attention', 'group_offload',
             'group_offload_blocks', 'compile', 'no_stage_offload', 'model_dir',
             'model_source', 'layerdiff_dir', 'depth_dir', 'save_to_psd',
             'activation_chunk_size', 'vram_trace', 'vram_limit_gb', 'disable_progressbar')
    settings = {name: getattr(args, name) for name in names}
    settings['save_intermediate_images'] = args.save_intermediates
    config = InferenceConfig(**settings)
    config.validate()
    records = []
    started = time.time()
    effective = config
    with InferenceEngine() as engine:
        for image in tqdm(images, disable=args.disable_progressbar):
            layer_count = 0
            with closing(engine.run(image, args.output, config)) as events:
                for event in events:
                    payload = event.payload
                    if event.kind == 'stage1':
                        layer_count = len(payload['layers'])
                    elif event.kind == 'stage3':
                        name = osp.splitext(osp.basename(image))[0]
                        records.append({
                            'src': image, 'name': name, 'layers': layer_count,
                            'parts': payload['parts'], 'psd': payload['psd'],
                            'depth_psd': osp.join(args.output, name + '_depth.psd') if args.save_to_psd else None,
                            'seconds': round(payload['total'], 1),
                            'peak_gb': round(payload['memory']['peak_allocated_bytes'] / 2**30, 2),
                            'memory': payload['memory'],
                        })
            effective = engine.last_config or config
            del payload
    if args.json:
        model_dir, _ = resolve_model_dir(effective.model_dir)
        repo_ld, repo_md = resolve_repo_dirs(model_dir, effective.nf4, effective.layerdiff_dir,
                                             effective.depth_dir, effective.model_source)
        summary = {'config': effective.as_dict() | {'srcp': args.srcp, 'output': args.output},
                   'model_dir_resolved': model_dir, 'repo_layerdiff': repo_ld, 'repo_depth': repo_md,
                   'images': records, 'total_seconds': round(time.time() - started, 1)}
        os.makedirs(args.output, exist_ok=True)
        path = osp.join(args.output, 'results.json')
        with open(path, 'w', encoding='utf-8') as stream:
            json.dump(summary, stream, ensure_ascii=False, indent=2)
        print(f'[json] {path}')
    return 0
