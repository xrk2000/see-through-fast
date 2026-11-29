"""CUDA diagnostics shared by CLI and WebUI; no allocator configuration at import."""
import os
import time

import logging
import torch

logger = logging.getLogger('seethrough.memory')


class MemoryTrace:
    """Own peak resets for a whole image, preserving maxima across stage resets."""

    def __init__(self, enabled=False):
        self.enabled = enabled
        self.stages = []
        self.peak_allocated = 0
        self.peak_reserved = 0
        self.label = 'prepare'
        self.started = time.perf_counter()
        self.active = torch.cuda.is_available()
        if self.active:
            torch.cuda.reset_peak_memory_stats()

    def snapshot(self):
        if not self.active:
            return {}
        stats = torch.cuda.memory_stats()
        free, total = torch.cuda.mem_get_info()
        backend = torch.cuda.get_allocator_backend()
        result = {
            'allocated_bytes': torch.cuda.memory_allocated(),
            'reserved_bytes': torch.cuda.memory_reserved(),
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
            'driver_free_bytes': free,
            'driver_total_bytes': total,
            'allocator': backend,
        }
        # These native-allocator counters are not meaningful for cudaMallocAsync.
        if backend == 'native':
            result['inactive_split_bytes'] = stats.get('inactive_split_bytes.all.current', 0)
            result['inactive_split_peak_bytes'] = stats.get('inactive_split_bytes.all.peak', 0)
            result['allocation_retries'] = stats.get('num_alloc_retries', 0)
            result['oom_count'] = stats.get('num_ooms', 0)
        return result

    def mark(self, next_label=None, error=None):
        if self.active:
            # Synchronize only diagnostic timing boundaries, never each denoising step.
            if self.enabled and error is None:
                torch.cuda.synchronize()
            data = self.snapshot()
            self.peak_allocated = max(self.peak_allocated, data['peak_allocated_bytes'])
            self.peak_reserved = max(self.peak_reserved, data['peak_reserved_bytes'])
            if self.enabled and error is None and os.environ.get('SEETHROUGH_VRAM_SUMMARY'):
                # 分配器分段明细,排查 reserved 与 allocated 的差额来源(默认关闭)
                summary = torch.cuda.memory_summary()
                for line in summary.splitlines()[:28]:
                    logger.info(f'[vram-summary:{self.label}] {line}')
        else:
            data = {}
        data.update(stage=self.label, seconds=round(time.perf_counter() - self.started, 4))
        if error is not None:
            data['error'] = str(error)
        self.stages.append(data)
        if self.enabled or error is not None:
            gib = 2**30
            logger.info(f"[vram:{self.label}] allocated={data.get('allocated_bytes', 0)/gib:.2f} "
                  f"peak={data.get('peak_allocated_bytes', 0)/gib:.2f} "
                  f"reserved={data.get('reserved_bytes', 0)/gib:.2f} "
                  f"reserved_peak={data.get('peak_reserved_bytes', 0)/gib:.2f} GiB")
        if self.active:
            torch.cuda.reset_peak_memory_stats()
        self.label = next_label or self.label
        self.started = time.perf_counter()
        return data

    def begin(self, label):
        if label != self.label:
            self.mark(label)

    def report(self):
        return {'peak_allocated_bytes': self.peak_allocated,
                'peak_reserved_bytes': self.peak_reserved, 'stages': list(self.stages),
                'configuration': getattr(self, 'configuration', {}),
                'allocator_environment': os.environ.get('PYTORCH_ALLOC_CONF',
                                                         os.environ.get('PYTORCH_CUDA_ALLOC_CONF'))}


def mark_phase(pipe, label):
    trace = getattr(pipe, 'memory_trace', None)
    if trace is not None:
        trace.begin(label)
