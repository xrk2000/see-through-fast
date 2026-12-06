# Vendored: SeedVR2 inference core (see-through-fast)

Upstream chain (SeedVR 核心 Apache-2.0;本目录 LICENSE 是 not-ski fork 的 MIT 许可,已与其上游仓库核对一致):
- ByteDance-Seed/SeedVR  (official SeedVR/SeedVR2 model code, Apache-2.0)
- numz/ComfyUI-SeedVR2_VideoUpscaler  (ComfyUI wrapper, Apache-2.0)
- not-ski/ComfyUI-SeedVR2  (this fork: standalone CLI, SDPA fallback, block-swap, VAE tiling, color_fix)

Copied at commit of clone on 2026-12-05 from https://github.com/not-ski/ComfyUI-SeedVR2 (main).
Excluded: src/interfaces (ComfyUI node glue), configs_7b, inference_cli.py (we drive src/ directly).

Local modifications by see-through-fast (marked in code where applicable):
- configs_3b/main.yaml: __object__.path lists replaced with seethrough.vendor.seedvr2.src.* dotted paths.
- all absolute `from src.` / `import src.` rewritten to `from seethrough.vendor.seedvr2.src.` / `import seethrough.vendor.seedvr2.src.`.
- src/__init__.py emptied: upstream re-exported ComfyUI glue (interfaces/ removed here) and
  eagerly imported every subsystem; submodules are imported directly instead.
- src/optimization/memory_manager.py: module-load VRAM prints de-emoji'd (GBK console crash).
- src/optimization/memory_manager.py: clear_rope_lru_caches 上游只查 module.get_axial_freqs
  的 cache_clear;但 FP8 兼容层 _stabilize_rope_computations 会把 get_axial_freqs 换成
  types.MethodType 包装(无 cache_clear 属性),真正的 lru_cache 挂在保存的
  _original_get_axial_freqs 上——该函数因此恒为 no-op。本地改为同时检查包装属性与
  _original_get_axial_freqs,使缓存真正被清空。
- src/core/model_manager.py: Comfy-Org converted checkpoints embed extra
  positive/negative_conditioning tensors that NaDiT does not define; they are popped
  before the strict load (inference embeddings come from pos_emb.pt/neg_emb.pt).
- loader-side (seethrough/sr_seedvr2.py, not vendored code): stdout/stderr reconfigured to
  errors='replace' because remaining upstream log strings carry emoji prefixes that crash
  GBK consoles; Chinese text and encoding are untouched.
- src/models/dit_v2/rope.py: NaMMRotaryEmbedding3d.get_freqs 上游固定请求
  get_axial_freqs(1024,128,128) 全表(fp32 ~7.9 GiB;T=1024 是视频帧数上限,单图
  SR 只用 l+f 行)——冷启动 GPU 常见 OOM 重试风暴。本地改为按需 T 轴
  (max(l+f)),lang rope 位置向量 torch.arange 与轴长无关,截短后保留位置与全表
  逐位相同(tests/test_sr_seedvr2.py 有等价性断言)。SEETHROUGH_SEEDVR2_ROPE_TIGHT=0
  恢复上游行为。
- src/core/generation.py: 收尾(generation_loop 的 finally)与每批次清理
  (clear_all_caches)上游会把 DiT/VAE 搬回 CPU——"单次调用/单进程"设计;
  逐部件连续 SR 时每件 ~3.6 GB PCIe 往返且常驻主机内存。默认跳过搬移
  (模型留在 GPU,由 seethrough/backend.py 在 SR 结束后统一释放并清 rope 缓存),
  SEETHROUGH_SEEDVR2_KEEP_ON_GPU=0 恢复上游行为。
- pos_emb.pt / neg_emb.pt (fixed prompt embeddings, ~0.6 MB each) shipped as constants.
- extra runtime deps vs upstream requirements: rotary_embedding_torch (rope.py), omegaconf.

Weights are NOT redistributed here: download via tools/download_models.py option 6/7
(ModelScope Comfy-Org/SeedVR2 default, SHA-256 verified).
