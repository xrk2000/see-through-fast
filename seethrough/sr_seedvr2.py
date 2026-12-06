'''SeedVR2-3B 可选导出超分(推理代码 MIT,模型权重 Apache-2.0)。

模型与推理代码 vendored(署名链见 vendor/seedvr2/VENDORED.md);权重不分发:
download_models.bat 选项 6(FP8,默认)/7(FP16),ModelScope Comfy-Org/SeedVR2
默认源,SHA-256 校验(见 sr_weights.py)。

一步扩散 SR、目标分辨率任意(非固定倍率):逐层 bbox 区域取整到 16 的倍数送
DiT(fp8 原生存储 + bf16 运算、block-swap 显存流式、VAE tiling),再缩回精确
目标尺寸;alpha 与 bleed 契约同 Real-CUGAN,骨架在 sr_common。
'''
import importlib.util
import os

from . import sr_weights

# SeedVR2 vendored 运行时依赖中,基础 requirements.txt 未包含的部分
# (与 requirements-sr.txt 保持一致;omegaconf/einops 等已在基础依赖里)。
# 预检避免用户在 vendored 导入链深处撞到难懂的 ModuleNotFoundError。
SR_EXTRA_DEPS = ('rotary_embedding_torch', 'psutil')

# DiT block-swap 块数。默认 0(全驻留):上游 generation_loop 的收尾按"单次调用/
# 单进程"设计会把整个 DiT 搬回 CPU,与逐部件多次调用不兼容,swap>0 的流式状态
# 在跨调用复用时未经验证(第二次调用会报权重在 CPU 的设备错),故默认全驻留。
# 收尾的搬回已由本地补丁短路(SEEDVR2_KEEP_ON_GPU,见 generation.py),
# 模型在多次调用间留在 GPU,由 backend 在 SR 结束后统一释放。
SEEDVR2_BLOCK_SWAP = int(os.environ.get('SEETHROUGH_SEEDVR2_BLOCK_SWAP', '0'))
SEEDVR2_VAE_TILE = (512, 512)
SEEDVR2_VAE_OVERLAP = (128, 128)
SEEDVR2_SEED = 666
SEEDVR2_MULT = 16  # DiT patch 对齐( latent/8 后再 /2 )


def assert_sr_deps():
    '''SeedVR2 增量依赖预检:缺包时抛 RuntimeError,给出 update_env.bat 行动指引。'''
    missing = [name for name in SR_EXTRA_DEPS if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(
            f'SeedVR2 超分运行依赖未安装({", ".join(missing)}):'
            f'双击仓库根目录的 update_env.bat(或 pip install -r requirements-sr.txt)后重试;'
            f'不使用 SeedVR2 超分则无需安装,选 Real-CUGAN 或缩放即可')


def load_seedvr2(model_dir=None, blocks_to_swap=None):
    '''载入 SeedVR2-3B runner(dit 按现存文件 fp8 优先);校验 SHA-256。'''
    import sys

    from .vendor.seedvr2.src.core.model_manager import configure_runner
    from .vendor.seedvr2.src.utils.debug import Debug

    assert_sr_deps()

    # vendored 上游日志带 emoji 前缀;GBK 控制台直接 print 会 UnicodeEncodeError。
    # 只改错误策略(不可编码字符替换为 ?),中文与编码不变。
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors='replace')
        except (AttributeError, ValueError):
            pass

    dit = sr_weights.seedvr2_dit_path(model_dir)
    vae = sr_weights.seedvr2_vae_target(model_dir)
    if dit is None or not vae.is_file():
        raise FileNotFoundError(
            'SeedVR2-3B 超分权重未下载:运行 download_models.bat 选项 6(FP8)或 7(FP16),'
            '或手动放到 models/SeeThrough/seedvr2/。')
    for path in (dit, vae):
        if not sr_weights.valid_seedvr2_file(path):
            raise ValueError(f'SeedVR2 权重 SHA-256 校验失败: {path},请重新下载。')
    debug = Debug(False)
    blocks = SEEDVR2_BLOCK_SWAP if blocks_to_swap is None else blocks_to_swap
    return configure_runner(
        dit.name, str(dit.parent), preserve_vram=True, debug=debug,
        # non_blocking 的 pinned 映射在 LayerDiff 之后的进程上下文里会触发
        # cudaErrorAlreadyMapped(驱动/分配器状态相关),故默认同步传输。
        block_swap_config={'blocks_to_swap': blocks, 'offload_io_components': False,
                           'use_non_blocking': False},
        vae_tiling_enabled=True, vae_tile_size=SEEDVR2_VAE_TILE,
        vae_tile_overlap=SEEDVR2_VAE_OVERLAP)


SEEDVR2_TILE = (1280, 1280)
SEEDVR2_TILE_OVERLAP = 128
# 单趟过大时,rope 的 freqs 切片与注意力激活随 token 数线性涨;且 vendored
# rope 在每个新形状缓存 miss 时重算固定尺寸的轴向频率表(get_axial_freqs
# (1024,128,128),单次 torch.cat ~7.9 GiB,与 piece 尺寸无关——实测 OOM 均
# 落在该分配),故改为分块重叠推理 + 线性混合,把瞬态峰值压回预算内。
# 块预算 = SEEDVR2_MAX_PIXELS(1536²):分块尺寸含**两侧**各 128 重叠,故
# tile 取 1280 使内部块恰为 1536²——tile=1536 时内部块可达 1792²(3.2MP),
# 超出预算 37%,8192 导出实测在该处 CUDA OOM(4096 及以下部件不触发分块,
# 故此前未暴露)。
SEEDVR2_MAX_PIXELS = 1536 * 1536


def _sr_single(runner, ext, target_hw):
    '''ext float32 [0,1] (h,w,3) -> 精确 target_hw 的 SR 结果(内部取整 16 倍数再缩回)。'''
    import torch
    from .vendor.seedvr2.src.core.generation import generation_loop

    th, tw = target_hw
    h16 = max(SEEDVR2_MULT, th // SEEDVR2_MULT * SEEDVR2_MULT)
    w16 = max(SEEDVR2_MULT, tw // SEEDVR2_MULT * SEEDVR2_MULT)
    x = torch.from_numpy(ext).permute(2, 0, 1)[None]
    x = torch.nn.functional.interpolate(x, size=(h16, w16), mode='bicubic', align_corners=False)
    # generation_loop 契约:(T,H,W,C) float16 0-1(与 ComfyUI/CLI 一致)
    images = x[0].permute(1, 2, 0).to(torch.float16).contiguous()[None]
    # 收尾补丁默认让 DiT 留在 GPU(首次调用由这里搬上,后续为 no-op);
    # VAE 由 generation_loop 每次自行搬上(上游 L394)。
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    runner.dit.to(device)
    out = generation_loop(runner, images, cfg_scale=1.0, seed=SEEDVR2_SEED,
                          res_w=min(h16, w16), batch_size=1, preserve_vram=True,
                          debug=runner.debug, block_swap_config=None, progress_callback=None)
    arr = out[0].float().clamp(0, 1)
    if (h16, w16) != (th, tw):
        arr = torch.nn.functional.interpolate(
            arr.permute(2, 0, 1)[None], size=(th, tw), mode='bicubic', align_corners=False)[0]
        arr = arr.permute(1, 2, 0)  # c h w -> h w c
    return arr.numpy()


def seedvr2_bbox(runner, ext, size):
    '''ext float32 [0,1] (h,w,3) -> SR 结果 (th,tw,3) float32 [0,1]。

    超过 SEEDVR2_MAX_PIXELS 的区域分块重叠推理(1536 + 128 重叠)线性混合防接缝。
    '''
    import numpy as np

    from .sr_common import side_weights

    th, tw = size
    if th * tw <= SEEDVR2_MAX_PIXELS:
        return _sr_single(runner, ext, (th, tw))
    tile, ov = SEEDVR2_TILE[0], SEEDVR2_TILE_OVERLAP
    stride = max(1, tile - 2 * ov)
    sh, sw = ext.shape[:2]
    out = np.zeros((th, tw, 3), np.float32)
    wsum = np.zeros((th, tw, 1), np.float32)
    for y0 in range(0, th, stride):
        ya, yb = max(0, y0 - ov), min(th, y0 + tile + ov)
        yb = max(yb, min(th, y0 + tile))
        wy = side_weights(yb - ya, ov, ya == 0, yb == th)
        # 输出空间定块,源坐标按输出/源比例反比映射切片
        sa, sb = max(0, ya * sh // th), min(sh, -(-yb * sh // th))
        sb = max(sb, sa + 1)
        for x0 in range(0, tw, stride):
            xa, xb = max(0, x0 - ov), min(tw, x0 + tile + ov)
            xb = max(xb, min(tw, x0 + tile))
            wx = side_weights(xb - xa, ov, xa == 0, xb == tw)
            ea, eb = max(0, xa * sw // tw), min(sw, -(-xb * sw // tw))
            eb = max(eb, ea + 1)
            piece = _sr_single(runner, ext[sa:sb, ea:eb], (yb - ya, xb - xa))
            w2 = (wy[:, None] * wx[None, :])[..., None]
            out[ya:yb, xa:xb] += piece * w2
            wsum[ya:yb, xa:xb] += w2
    return out / np.maximum(wsum, 1e-6)


def upscale_rgba_layers(layers, fullpage, target, runner):
    '''逐层 RGBA:RGB 走 SeedVR2-3B,alpha 单独 LANCZOS4/AREA,bbox 贴回(骨架 sr_common)。'''
    from .sr_common import upscale_rgba
    return upscale_rgba(layers, fullpage, target,
                        lambda ext, size: seedvr2_bbox(runner, ext, size))
