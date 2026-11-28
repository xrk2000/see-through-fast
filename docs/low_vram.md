# NF4 低显存模式

低显存策略以保留 NF4、目标分辨率和采样步数为前提，默认不会自动开启，也不会修改 Marigold 的执行策略。

## 三个独立选项

| 选项 | 行为 | 使用建议 |
|---|---|---|
| `--low_vram` | 将 LayerDiff UNet 尚未使用的跳连特征存到 CPU，需要时取回；权重和量化状态不改变 | 质量优先时先使用这一项 |
| `--frame_microbatch` | 在低显存模式中把独立的卷积、归一化、空间注意力等运算逐帧执行；跨帧注意力仍联合处理所有图层 | 需要进一步降低峰值时显式开启；不同矩阵/卷积批次可能带来数值差异 |
| `--vae_on_cpu` | LayerDiff 普通及透明 VAE 在 CPU float32 编解码，NF4 UNet 仍在 GPU 推理 | 很慢且占用更多系统内存的可选兜底，不作为默认推荐 |

`frame_microbatch` 必须配合 `low_vram`。这些选项不能与 `compile`、`group_offload` 或 `no_stage_offload` 同时使用。CPU VAE 必须使用 `decode_batch=1`、`attention=auto`；CPU 注意力被限制到内存高效的 SDPA 内核，不允许静默退回巨大注意力矩阵。系统/PyTorch 不支持该内核时会报错。

CPU 编码继续从 CUDA 随机流生成后验噪声，避免模型首次加载消耗 CPU 随机数而导致缓存前后结果不稳定。CPU float32 与 GPU bfloat16 的数值仍可能不同，不能据此承诺逐像素等效。

## 使用

8GB 部署可先尝试 NF4、1536、30 步、低显存模式；关闭其他占用显存的程序。默认自动推荐仍保守，不会自动把所有 8GB 用户切到 1536。

```bat
python run_infer.py --srcp image.png --nf4 --low_vram --resolution 1536 --export_size 2048 --steps 30 --resolution_depth 768 --depth_steps 4 --save_to_psd --json
```

进一步降低去噪工作集：

```bat
python run_infer.py --srcp image.png --nf4 --low_vram --frame_microbatch --resolution 1536 --export_size 2048 --steps 30 --save_to_psd --json
```

需要显式 CPU 编解码时再增加 `--vae_on_cpu`。先用较小分辨率检查耗时和系统内存，再提高分辨率；这不是已经通过真实 8GB 显卡验收的 2048 配方。

WebUI 在“高级选项”中提供对应复选框；HTTP multipart 使用 `low_vram/frame_microbatch/vae_on_cpu=1/0`，MCP submit 使用同名布尔字段。未指定时全部为 false。低显存开关不会自行开启 NF4，直连 HTTP 的用户仍需显式传 `nf4=1`。

## 1536 完整对照

环境：RTX 5080 16GB，Windows，PyTorch 2.10.0+cu130，Diffusers 0.39.0，bitsandbytes 0.50.0。同一张输入、NF4、1536 推理、2048 导出、种子 42、图层 30 步、深度 768/4 步、激活分块 1024。基线来自修改前源码快照。

| 模式 | 分配预算 | 整图 allocated 峰值 | 身体去噪峰值 | 本轮耗时 |
|---|---:|---:|---:|---:|
| 原有模式 | 14 GiB | 7.24 GiB | 7.24 GiB | 345 秒 |
| 只卸载跳连 | 7 GiB | **6.66 GiB** | **6.66 GiB** | 395 秒 |
| 跳连卸载 + 逐帧运算 | 7 GiB | **5.74 GiB** | **4.00 GiB** | 336 秒 |

耗时为单次观测，期间也有 CPU 开发验证工作，不据此声称逐帧模式一定更快或给出固定减速倍率。

**只卸载跳连：** 本例 24 个阶段一图层逐像素一致；最终 17 个 PSD 部件的名称、顺序、边界和像素也全部一致。

**进阶逐帧运算：** 最终部件集合仍为相同的 17 个，但不是逐像素一致。有效区域的预乘 RGB 平均绝对误差多数低于 1/255；本例头饰差异较大，约 3.85/255，Alpha 区域 IoU 约 0.963。因此质量优先默认只启用跳连卸载，进阶模式另行选择。

上述是 16GB 卡上的 **7 GiB 分配预算验证**，不是实际 8GB 显卡的验证。驱动、桌面、其他进程、模型版本和输入都会影响真实部署余量；6GB 档本轮未做完整高分辨率验收。

## 2048 瓶颈与 CPU 兜底的边界

2048、NF4、低显存+逐帧模式的短步数诊断，得到：

| 子阶段 | allocated 峰值 |
|---|---:|
| 身体编码 | 6.23 GiB |
| 身体去噪 | 5.05 GiB |
| 普通 SD-VAE 解码 | **9.91 GiB** |
| 透明 VAE 解码 | 3.42 GiB |
| Marigold 编码／去噪／解码 | 3.56 / 3.18 / 2.45 GiB |

这项诊断用于定位工作集，不是 2048/30 步质量验收。当前 GPU 编解码模式仍不能宣称 8GB 可运行 2048：UNet 已卸载时，普通 VAE 的高分辨率解码仍会超过预算。继续搬 UNet 权重解决不了这个峰值。

CPU 兜底已通过 512 分辨率、2 步的完整身体/头部/深度流程，并验证从普通 OOM 恢复、切换低显存/微批/CPU VAE、再回到正常模式的缓存与设备状态。

独立 CPU 单帧解码（8 个 CPU 线程）观测：

| 分辨率 | 普通 VAE / 透明 VAE 耗时 | 进程峰值工作集 |
|---|---:|---:|
| 512 | 3.59 / 0.59 秒 | 2.88 GiB |
| 1024 | 14.97 / 2.31 秒 | 7.58 GiB |

完整流程还会持有其他模型和图层，系统内存需求高于这项独立测量。尚未完成 CPU VAE 的 2048 多帧完整验收，不承诺 32GB RAM 足够或给出固定耗时。

## 实现与测试

- [低显存操作](../modules/layerdiffuse/low_vram.py) 不修改任何参数、量化状态或跨帧注意力，也不引入持久的任务缓冲区。
- [UNet](../modules/layerdiffuse/layerdiff3d.py) 与 [Transformer](../modules/layerdiffuse/transformer3d.py) 仅在显式开启、eval 且禁用梯度时使用新路径；默认及训练路径保持原状。
- [运行时放置](../seethrough/runtime/placement.py) 只对 LayerDiff 启用这些选项；Marigold 的默认 768 深度推理和组件卸载保持不变。
- `--vram_trace` 额外细分普通/透明 VAE 解码，仍由统一 MemoryTrace 保存整图峰值。
- 验证涵盖真实小型 UNet 的完整跨帧依赖与数值对照、模式开关、CLI/Web/MCP、真实 multipart、CPU RNG、OOM 恢复和缓存重建。

本地完整对照与源码快照保存在被 Git 忽略的 `output_bench/low_vram_eval/`；输入图片和原始运行产物不随仓库分发。
