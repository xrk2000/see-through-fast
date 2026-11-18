"""Allocator defaults for the standalone entry points; this module never imports torch."""
import os
import sys


def configure_allocator():
    """Limit splitting large cached blocks on Windows, preserving explicit settings.

    Call before importing torch. Embedded callers that already imported torch
    should configure the allocator in their own process environment instead.
    """
    if sys.platform != 'win32':
        return False
    if 'PYTORCH_ALLOC_CONF' in os.environ or 'PYTORCH_CUDA_ALLOC_CONF' in os.environ:
        return False
    if 'torch' in sys.modules:
        return False
    os.environ['PYTORCH_ALLOC_CONF'] = 'max_split_size_mb:128'
    return True
