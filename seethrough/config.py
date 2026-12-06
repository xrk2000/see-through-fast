"""Inference configuration shared by CLI, HTTP and MCP; standard library only."""
from dataclasses import asdict, dataclass, replace
import math

ATTENTION_BACKENDS = ('auto', 'sdpa_flash', 'sdpa_cudnn', 'sage', 'flash')
SUBMIT_PARAMETER_SCHEMA = {
    'resolution': {'type': 'integer', 'description': 'Layer inference resolution'},
    'resolution_depth': {'type': 'integer', 'description': 'Depth inference resolution; omitted=auto by VRAM (512/768 tiers), -1 matches inference resolution'},
    'export_size': {'type': 'integer', 'description': 'One-shot PSD canvas size (CLI only; 0 keeps inference size). Web/MCP default to inference size and export on demand after extraction'},
    'steps': {'type': 'integer', 'minimum': 1},
    'depth_steps': {'type': 'integer', 'minimum': -1},
    'seed': {'type': 'integer'},
    'attention': {'type': 'string', 'enum': list(ATTENTION_BACKENDS)},
    'nf4': {'type': 'boolean'},
    'low_vram': {'type': 'boolean', 'description': 'Reduce LayerDiff activation memory; requires stage offload'},
    'frame_microbatch': {'type': 'boolean', 'description': 'Process LayerDiff UNet frames separately; requires low_vram=true'},
    'vae_on_cpu': {'type': 'boolean', 'description': 'Run LayerDiff VAE encode/decode on CPU in float32 (slower); requires attention=auto'},
    'tblr_split': {'type': 'boolean', 'description': 'Legacy: enables both left/right and hair front/back splits'},
    'lr_split': {'type': 'boolean', 'description': 'Split arms, legs, footwear, eyes, brows and ears into left/right parts'},
    'hair_split': {'type': 'boolean', 'description': 'Split hair into front/back parts (LaMa inpainting)'},
    'upscaler': {'type': 'string', 'enum': ['off', 'cugan', 'seedvr2'],
                 'description': 'One-shot export upscaler (CLI only; Web/MCP default off and '
                                'pick the upscaler per on-demand export after extraction): '
                                'off=none; cugan=Real-CUGAN conservative 4x; '
                                'seedvr2=SeedVR2-3B one-step diffusion (weights downloaded separately)'},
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
    resolution_depth: int | None = None
    steps: int = 30
    depth_steps: int = -1
    seed: int = 42
    tblr_split: bool = False
    lr_split: bool = False
    hair_split: bool = False
    upscaler: str = 'off'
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
    low_vram: bool = False
    vae_on_cpu: bool = False
    frame_microbatch: bool = False

    def validate(self):
        for name in ('steps', 'decode_batch', 'group_offload_blocks'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('resolution', 'export_size', 'resolution_depth', 'depth_steps', 'seed', 'activation_chunk_size'):
            value = getattr(self, name)
            if value is None and name in ('resolution', 'export_size', 'resolution_depth'):
                continue
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f'{name} must be an integer')
        if self.resolution is not None and self.resolution <= 0:
            raise ValueError('resolution must be positive')
        if self.export_size is not None and self.export_size < 0:
            raise ValueError('export_size must be nonnegative')
        if self.resolution_depth is not None and self.resolution_depth != -1 and self.resolution_depth <= 0:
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
        for name in ('low_vram', 'vae_on_cpu', 'frame_microbatch'):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f'{name} must be a boolean')
        validate_low_vram_options(self.low_vram, self.vae_on_cpu, frame_microbatch=self.frame_microbatch,
                                  compile_unet=self.compile,
                                  group_offload=self.group_offload,
                                  component_offload=not self.no_stage_offload,
                                  decode_batch=self.decode_batch, attention=self.attention)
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
                            export_size=rec.get('export_size') if self.export_size is None else self.export_size,
                            resolution_depth=(rec.get('resolution_depth', 768) if self.resolution_depth is None
                                              else self.resolution_depth))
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


def validate_low_vram_options(low_vram=False, vae_on_cpu=False, *, frame_microbatch=False,
                              compile_unet=False, group_offload=False, component_offload=True,
                              decode_batch=1, attention='auto'):
    if frame_microbatch and not low_vram:
        raise ValueError('frame_microbatch requires low_vram=True')
    if vae_on_cpu and decode_batch != 1:
        raise ValueError('vae_on_cpu requires decode_batch=1 to bound CPU memory')
    if vae_on_cpu and attention != 'auto':
        raise ValueError("vae_on_cpu requires attention='auto' for CPU attention support")
    if not (low_vram or vae_on_cpu):
        return
    conflicts = [name for name, enabled in (('compile', compile_unet),
                 ('group_offload', group_offload), ('no_stage_offload', not component_offload)) if enabled]
    if conflicts:
        raise ValueError('low_vram / vae_on_cpu cannot be combined with ' + ', '.join(conflicts))


def effective_split_flags(cfg):
    '''拆分开关生效值:兼容旧 tblr_split(= 两者同开),返回 lr_split / hair_split。接受配置对象或 dict。'''
    def _get(name):
        if isinstance(cfg, dict):
            return cfg.get(name, False)
        return getattr(cfg, name, False)
    tblr = bool(_get('tblr_split'))
    return {'lr_split': bool(_get('lr_split')) or tblr,
            'hair_split': bool(_get('hair_split')) or tblr}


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
        'export_size': _round_int(form.get('export_size', 0), 0, 0, 8192, 64),
        'resolution_depth': _round_int(form.get('resolution_depth', 768), 768, 256, 4096, 64),
        'steps': _round_int(form.get('steps', 30), 30, 1, 200),
        'depth_steps': _round_int(form.get('depth_steps', -1), -1, -1, 100),
        'seed': _round_int(form.get('seed', 42), 42, 0, 2**31-1),
        'group_offload_blocks': _round_int(form.get('group_offload_blocks', 1), 1, 1, 16),
        'attention': form.get('attention', 'auto'),
        'activation_chunk_size': chunk, 'vram_limit_gb': budget,
    }
    for name in ('nf4', 'low_vram', 'vae_on_cpu', 'frame_microbatch', 'tblr_split', 'lr_split', 'hair_split',
                 'no_stage_offload', 'group_offload', 'compile', 'vram_trace'):
        cfg[name] = form.get(name) == '1'
    # 超分开关(一次性导出,兼容 API 客户端显式传参;WebUI 表单不再提供,
    # 拆图后由按需导出选择):枚举 off/cugan/seedvr2;兼容旧 bool/'1'/'0' 表单值(True→cugan)
    up = form.get('upscaler', 'off')
    if isinstance(up, bool):
        up = 'cugan' if up else 'off'
    up = str(up).strip().lower()
    up = {'true': 'cugan', 'false': 'off', '1': 'cugan', '0': 'off', '': 'off'}.get(up, up)
    if up not in ('off', 'cugan', 'seedvr2'):
        raise ValueError('未知的超分模型(off/cugan/seedvr2)')
    cfg['upscaler'] = up
    if cfg['attention'] not in ATTENTION_BACKENDS:
        raise ValueError('未知的注意力后端')
    if cfg['depth_steps'] == 0:
        raise ValueError('深度步数必须为正整数或 -1')
    validate_low_vram_options(cfg['low_vram'], cfg['vae_on_cpu'], frame_microbatch=cfg['frame_microbatch'],
                              compile_unet=cfg['compile'],
                              group_offload=cfg['group_offload'],
                              component_offload=not cfg['no_stage_offload'], attention=cfg['attention'])
    return cfg
