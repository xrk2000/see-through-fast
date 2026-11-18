"""Process-local CUDA allocator budgets; importing this module does not query CUDA."""
import math
import sys

import torch


_applied_fractions = {}


def configure_memory_budget(limit_gb=None):
    """Apply an explicit GiB cap, or Windows' automatic 90% cap.

    None leaves existing allocator settings untouched on other platforms. Zero
    explicitly restores the full-device allowance. Only idle allocator blocks
    are released when the effective budget changes; live model weights stay put.
    """
    if limit_gb is not None:
        try:
            limit_gb = float(limit_gb)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError('vram_limit_gb must be a finite nonnegative number') from error
        if not math.isfinite(limit_gb) or limit_gb < 0:
            raise ValueError('vram_limit_gb must be a finite nonnegative number')
    if limit_gb is None and sys.platform != 'win32':
        return None
    if not torch.cuda.is_available():
        return None

    device = torch.cuda.current_device()
    total_bytes = torch.cuda.get_device_properties(device).total_memory
    total_gb = total_bytes / 2**30
    if limit_gb is None:
        fraction = 0.9
    elif limit_gb == 0:
        fraction = 1.0
    else:
        fraction = min(limit_gb / total_gb, 1.0)
    previous = _applied_fractions.get(device)
    if previous != fraction:
        torch.cuda.set_per_process_memory_fraction(fraction, device)
        # A fresh allocator starts at 1.0; removing a limit then needs no flush.
        if fraction != (1.0 if previous is None else previous):
            torch.cuda.empty_cache()
        _applied_fractions[device] = fraction
    return {'requested_gb': limit_gb, 'limit_gb': total_gb * fraction,
            'total_gb': total_gb, 'fraction': fraction, 'device': device,
            'source': 'windows_default' if limit_gb is None else 'explicit'}
