"""Inference configuration shared by CLI, HTTP and MCP; standard library only."""
from dataclasses import asdict, dataclass, replace
import math

ATTENTION_BACKENDS = ('auto', 'sdpa_flash', 'sdpa_cudnn', 'sage', 'flash')
SUBMIT_PARAMETER_SCHEMA = {
    'resolution': {'type': 'integer', 'description': 'Layer inference resolution'},
    'export_size': {'type': 'integer', 'description': 'PSD canvas size; 0 keeps inference size'},
    'resolution_depth': {'type': 'integer', 'description': 'Depth inference resolution'},
    'steps': {'type': 'integer', 'minimum': 1},
    'depth_steps': {'type': 'integer', 'minimum': -1},
    'seed': {'type': 'integer'},
    'attention': {'type': 'string', 'enum': list(ATTENTION_BACKENDS)},
    'nf4': {'type': 'boolean'},
    'tblr_split': {'type': 'boolean'},
    'no_stage_offload': {'type': 'boolean'},
    'group_offload': {'type': 'boolean'},
    'group_offload_blocks': {'type': 'integer', 'minimum': 1},
    'compile': {'type': 'boolean'},
    'activation_chunk_size': {'type': 'integer', 'minimum': 0, 'default': 1024},
    'vram_trace': {'type': 'boolean'},
    'vram_limit_gb': {'type': 'number', 'minimum': 0, 'description': 'GiB; omitted=automatic, 0=unlimited'},
}


@dataclass(frozen=True)
class InferenceConfig:
    nf4: bool | None = None
    resolution: int | None = None
    export_size: int | None = None
    resolution_depth: int = 768
    steps: int = 30
    depth_steps: int = -1
    seed: int = 42
    tblr_split: bool = False
    decode_batch: int = 1
    attention: str = 'auto'
    group_offload: bool = False
    group_offload_blocks: int = 1
    compile: bool = False
    no_stage_offload: bool = False
    model_dir: str | None = None
    layerdiff_dir: str | None = None
    depth_dir: str | None = None
    save_to_psd: bool = True
    model_source: str | None = None
    activation_chunk_size: int = 1024
    vram_trace: bool = False
    vram_limit_gb: float | None = None
    disable_progressbar: bool = False
    save_intermediate_images: bool = False

    def validate(self):
        for name in ('steps', 'decode_batch', 'group_offload_blocks'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('resolution', 'export_size', 'resolution_depth', 'depth_steps', 'seed', 'activation_chunk_size'):
            value = getattr(self, name)
            if value is None and name in ('resolution', 'export_size'):
                continue
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f'{name} must be an integer')
        if self.resolution is not None and self.resolution <= 0:
            raise ValueError('resolution must be positive')
        if self.export_size is not None and self.export_size < 0:
            raise ValueError('export_size must be nonnegative')
        if self.resolution_depth != -1 and self.resolution_depth <= 0:
            raise ValueError('resolution_depth must be positive or -1')
        if self.depth_steps != -1 and self.depth_steps <= 0:
            raise ValueError('depth_steps must be positive or -1')
        if self.activation_chunk_size < 0:
            raise ValueError('activation_chunk_size must be nonnegative')
        if self.attention not in ATTENTION_BACKENDS:
            raise ValueError(f'Unknown attention backend: {self.attention}')
        if self.vram_limit_gb is not None:
            try:
                budget = float(self.vram_limit_gb)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError('vram_limit_gb must be a finite nonnegative number') from error
            if not math.isfinite(budget) or budget < 0:
                raise ValueError('vram_limit_gb must be a finite nonnegative number')
        if self.nf4 is not None and not isinstance(self.nf4, bool):
            raise ValueError('nf4 must be a boolean or None')
        return self

    def resolve(self, recommend, supports_nf4):
        self.validate()
        rec = recommend() if any(v is None for v in (self.nf4, self.resolution, self.export_size)) else {}
        nf4 = rec.get('nf4', False) if self.nf4 is None else self.nf4
        notices = []
        if nf4 and not supports_nf4():
            if self.nf4 is not None:
                raise RuntimeError('NF4 requires bitsandbytes support on this device')
            nf4 = False
            notices.append('NF4 unavailable; automatic configuration uses bf16')
        effective = replace(self, nf4=nf4,
                            resolution=rec.get('resolution') if self.resolution is None else self.resolution,
                            export_size=rec.get('export_size') if self.export_size is None else self.export_size)
        if effective.nf4 and effective.compile:
            notices.append('compile is disabled for NF4')
            effective = replace(effective, compile=False)
        if effective.nf4 and effective.group_offload:
            notices.append('group_offload is disabled for NF4')
            effective = replace(effective, group_offload=False)
        effective.validate()
        return ResolvedConfig(effective, tuple(notices))

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class ResolvedConfig:
    config: InferenceConfig
    notices: tuple[str, ...] = ()

    @property
    def stage_offload(self):
        cfg = self.config
        return not (cfg.no_stage_offload or cfg.group_offload or cfg.compile)


def _round_int(value, default, lo, hi, div=1):
    try:
        value = int(float(value))
    except (TypeError, ValueError, OverflowError):
        value = default
    if div > 1 and value > 0:
        value = (value // div) * div
    return max(lo, min(hi, value))


def normalize_web_config(form):
    """Preserve the existing HTTP defaults and clamping independently of CLI auto defaults."""
    try:
        chunk = int(form.get('activation_chunk_size', '1024'))
    except (TypeError, ValueError) as error:
        raise ValueError('分块大小必须为非负整数（0 表示关闭）') from error
    if chunk < 0:
        raise ValueError('分块大小必须为非负整数（0 表示关闭）')
    raw_limit = str(form.get('vram_limit_gb', '')).strip()
    try:
        budget = float(raw_limit) if raw_limit else None
    except (ValueError, OverflowError) as error:
        raise ValueError('显存预算必须为非负有限数（留空自动，0 不限）') from error
    if budget is not None and (not math.isfinite(budget) or budget < 0):
        raise ValueError('显存预算必须为非负有限数（留空自动，0 不限）')
    cfg = {
        'resolution': _round_int(form.get('resolution', 2048), 2048, 256, 4096, 64),
        'export_size': _round_int(form.get('export_size', 2048), 2048, 0, 4096, 64),
        'resolution_depth': _round_int(form.get('resolution_depth', 768), 768, 256, 4096, 64),
        'steps': _round_int(form.get('steps', 30), 30, 1, 200),
        'depth_steps': _round_int(form.get('depth_steps', -1), -1, -1, 100),
        'seed': _round_int(form.get('seed', 42), 42, 0, 2**31-1),
        'group_offload_blocks': _round_int(form.get('group_offload_blocks', 1), 1, 1, 16),
        'attention': form.get('attention', 'auto'),
        'activation_chunk_size': chunk, 'vram_limit_gb': budget,
    }
    for name in ('nf4', 'tblr_split', 'no_stage_offload', 'group_offload', 'compile', 'vram_trace'):
        cfg[name] = form.get(name) == '1'
    if cfg['attention'] not in ATTENTION_BACKENDS:
        raise ValueError('未知的注意力后端')
    if cfg['depth_steps'] == 0:
        raise ValueError('深度步数必须为正整数或 -1')
    return cfg
