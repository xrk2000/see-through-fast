import logging
logger = logging.getLogger("seethrough.hardware")
_NF4_OK = None

def nf4_supported():
    import torch
    '''功能探测:本机 bitsandbytes 能否真做 NF4 前向(结果缓存)。

    兼容性事实:主流 RTX 20/30/40/50 系均支持;RTX 50(Blackwell)需较新 bitsandbytes
    (本项目要求 >=0.45);太老的卡(Maxwell 及更早)/个别驱动异常会探测失败。
    探测 = 建一个 Linear4bit 并前向一次,覆盖"包能 import 但内核跑不了"的情况。'''
    global _NF4_OK
    if _NF4_OK is not None:
        return _NF4_OK
    if not torch.cuda.is_available():
        return False
    try:
        from bitsandbytes.nn import Linear4bit
        # Match the 64-element quantization block to avoid a probe-only fallback warning.
        m = Linear4bit(64, 8, bias=False).to('cuda')
        m(torch.randn(4, 64, device='cuda', dtype=torch.bfloat16))
        _NF4_OK = True
    except Exception as e:
        logger.info(f'[nf4] 探测失败,本机 bitsandbytes 不可用: {e}')
        _NF4_OK = False
    return _NF4_OK


def recommend_config():
    import torch
    '''按显存推荐默认配置(Live2D 用途:导出画布取 1024/2048 标准档)。

    分档保留历史保守默认值，不代表推理分辨率硬上限。
    激活分块、组件卸载和分配器预算已降低高分辨率峰值；
    RTX 5080 16GB 已通过 1792/2048 的完整测试，具体配置见显存报告。
    其他容量档位的分配器限额测试不能代替对应显卡的实机测试。'''
    # 默认推理分辨率对齐 See-through 上游默认值 1280;更高分辨率可手动上调,
    # 小显存档在 1280 之前按容量降档。
    if not torch.cuda.is_available():
        return {'vram_gb': 0, 'nf4': True, 'resolution': 768, 'export_size': 1024,
                'resolution_depth': 512}
    vram = torch.cuda.get_device_properties(0).total_memory / 2**30
    # 深度分辨率与图层分辨率解耦:深度图最终会放大回画布,8GB 档取 512 留足余量
    if vram < 8:
        rec = {'nf4': True, 'resolution': 768, 'export_size': 1024, 'resolution_depth': 512}
    elif vram < 10:
        rec = {'nf4': True, 'resolution': 1024, 'export_size': 1024, 'resolution_depth': 768}
    elif vram < 14:
        rec = {'nf4': True, 'resolution': 1280, 'export_size': 2048, 'resolution_depth': 768}
    elif vram < 18:
        rec = {'nf4': True, 'resolution': 1280, 'export_size': 2048, 'resolution_depth': 768}
    else:
        rec = {'nf4': False, 'resolution': 1280, 'export_size': 2048, 'resolution_depth': 768}
    rec['vram_gb'] = round(vram)
    return rec


