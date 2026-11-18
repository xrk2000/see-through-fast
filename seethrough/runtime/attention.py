import torch
import logging
logger = logging.getLogger("seethrough.attention")
ATTN_ORIG_SDPA = None

def _unsupported_attention(error):
    if isinstance(error, torch.OutOfMemoryError):
        return False
    text = str(error).lower()
    return any(token in text for token in (
        'no available kernel', 'no viable backend', 'not compiled with',
        'not supported', 'not implemented', 'unsupported', 'requires sm',
    )) and not any(token in text for token in (
        'out of memory', 'illegal memory', 'device-side assert', 'unknown error',
        'launch failure', 'misaligned address',
    ))


def apply_attention_backend(name):
    '''把 F.scaled_dot_product_attention 路由到指定后端(幂等,可重复调用)。返回统计 dict。

    auto       不接管:SDPA 自动调度,flash / cuDNN / mem-efficient 按形状选择(默认,推荐)
    sdpa_flash 强制 SDPA 只用 flash 后端;不支持时自动回退
    sdpa_cudnn 强制 SDPA 只用 cuDNN 后端;不支持时自动回退
    sage       SageAttention(INT8 QK 量化),需 sageattention 包
    flash      FlashAttention(flash_attn=FA2 / flash_attn_interface=FA3),需自行安装
    '''
    global ATTN_ORIG_SDPA
    import torch.nn.functional as F
    stats = {'backend': name, 'used': 0, 'fallback': 0, 'reasons': {}}
    if ATTN_ORIG_SDPA is not None:  # 先还原,保证可重复应用
        F.scaled_dot_product_attention = ATTN_ORIG_SDPA
        ATTN_ORIG_SDPA = None
    if name in (None, '', 'auto'):
        return stats

    orig = F.scaled_dot_product_attention
    ATTN_ORIG_SDPA = orig

    def fallback(query, key, value, attn_mask, dropout_p, is_causal, scale, kw):
        stats['fallback'] += 1
        return orig(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                    is_causal=is_causal, scale=scale, **kw)

    def backend_failure(error, query, key, value, attn_mask, dropout_p, is_causal, scale, kw):
        if not _unsupported_attention(error):
            raise error
        reason = str(error)
        if reason not in stats['reasons']:
            logger.info(f'[attn] {name} fallback: {reason}; shape={tuple(query.shape)} dtype={query.dtype}')
        stats['reasons'][reason] = stats['reasons'].get(reason, 0) + 1
        return fallback(query, key, value, attn_mask, dropout_p, is_causal, scale, kw)

    if name == 'sage':
        try:
            from sageattention import sageattn
        except ImportError:
            logger.info('[warn] 未安装 sageattention 包,注意力回退 auto')
            return apply_attention_backend('auto')

        def patched(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
            usable = (attn_mask is None and dropout_p == 0.0 and query.dim() == 4
                      and query.dtype in (torch.float16, torch.bfloat16)
                      and query.shape[-1] in (32, 40, 64, 80, 96, 128, 160, 192, 256))
            if not usable:
                return fallback(query, key, value, attn_mask, dropout_p, is_causal, scale, kw)
            try:
                out = sageattn(query, key, value, tensor_layout='HND',
                               is_causal=is_causal, sm_scale=scale)
                stats['used'] += 1
                return out
            except (RuntimeError, NotImplementedError) as error:
                return backend_failure(error, query, key, value, attn_mask, dropout_p, is_causal, scale, kw)

    elif name in ('sdpa_flash', 'sdpa_cudnn'):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        backend = SDPBackend.FLASH_ATTENTION if name == 'sdpa_flash' else SDPBackend.CUDNN_ATTENTION

        def patched(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
            try:
                with sdpa_kernel(backend):
                    out = orig(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                               is_causal=is_causal, scale=scale, **kw)
                stats['used'] += 1
                return out
            except RuntimeError as error:
                return backend_failure(error, query, key, value, attn_mask, dropout_p, is_causal, scale, kw)

    elif name == 'flash':
        fa_func = None
        try:
            from flash_attn import flash_attn_func as fa_func       # FA2
        except ImportError:
            try:
                from flash_attn_interface import flash_attn_func as fa_func  # FA3
            except ImportError:
                fa_func = None
        if fa_func is None:
            logger.info('[warn] 未安装 flash-attn(FA2/FA3 均无),注意力回退 auto;'
                  '安装:pip install flash-attn --no-build-isolation')
            return apply_attention_backend('auto')

        def patched(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
            usable = (attn_mask is None and dropout_p == 0.0 and query.dim() == 4
                      and query.dtype in (torch.float16, torch.bfloat16)
                      and query.shape[-1] <= 256)
            if not usable:
                return fallback(query, key, value, attn_mask, dropout_p, is_causal, scale, kw)
            try:
                q, k, v = (t.transpose(1, 2) for t in (query, key, value))  # [B,H,S,D] -> [B,S,H,D]
                out = fa_func(q, k, v, causal=is_causal, softmax_scale=scale)
                stats['used'] += 1
                return out.transpose(1, 2)
            except (RuntimeError, NotImplementedError) as error:
                return backend_failure(error, query, key, value, attn_mask, dropout_p, is_causal, scale, kw)

    else:
        raise ValueError(f'unknown attention backend: {name}')

    F.scaled_dot_product_attention = patched
    return stats

