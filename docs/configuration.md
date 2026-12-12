# 配置参考

[返回 README](../README.md) · [接口与集成](api.md) · [低显存模式](low_vram.md)

配置以 [InferenceConfig 与 HTTP 归一化](../seethrough/config.py)、[CLI 参数](../seethrough/cli.py)为准。项目不会自动加载 `.env`；请在启动进程的终端、服务管理器或 MCP 客户端中设置环境变量。

## 入口与默认值

| 入口 | `nf4` / `resolution` 未指定时 | PSD 导出 |
|---|---|---|
| CLI / Python 引擎 | 两项中任意一项为 `None` 就查询推荐，仅补齐缺省项（`resolution_depth` / `export_size` 随之补齐，无需单独缺省） | CLI 须加 `--save_to_psd`；Python 配置默认开启 |
| HTTP `POST /api/submit` | `nf4=false` / `resolution=2048`，不自动查询推荐；`export_size` 固定为 `0`（推理尺寸），放大在拆图完成后按需导出 | 开启 |
| Web 页面 | 首页将推荐值填入表单，提交的是表单当前值；导出画布 / 超分不在提交表单中 | 开启 |
| MCP `submit` | **只有 `nf4` / `resolution` / `resolution_depth` 全部未指定或为 `null` 才查询推荐**；任一项显式指定时，其余项采用 HTTP 默认值 | 开启 |

例如 MCP 仅传 `{"nf4": true}` 时，分辨率按推荐补齐。推荐查询失败时也会使用 HTTP 默认值。希望固定行为时，应显式提供这些项。导出画布与超分算法见下文「按需导出」。

[推荐策略](../seethrough/runtime/hardware.py)按设备总显存（GiB，分档前不取整）选择参数。这是配置规则，不是容量保证或性能结论：

| 条件 | `nf4` | `resolution` | `export_size`(CLI 一次性) | `resolution_depth` |
|---|---|---|---|---|
| 无可用 CUDA，或总显存 `< 8` | `true` | 768 | 1024 | 512 |
| `8 ≤ 总显存 < 10` | `true` | 1024 | 1024 | 768 |
| `10 ≤ 总显存 < 14` | `true` | 1280 | 2048 | 768 |
| `14 ≤ 总显存 < 18` | `true` | 1280 | 2048 | 768 |
| 总显存 `≥ 18` | `false` | 1280 | 2048 | 768 |

默认推理分辨率对齐 See-through 上游默认值 1280；显存充足的档位不再自动上调，想要更高分辨率时手动选择（▲▼ 步进或下拉）。

`GET /api/recommend` 返回原始推荐，未验证 NF4 可用性；首页会探测 NF4，不可用时取消勾选。CLI / Python 的自动 NF4 不可用时回退 bf16，显式 `nf4=true` 则报错。MCP 将推荐结果作为显式 HTTP 参数发送，所以推荐 NF4 不等于已通过功能探测。无 CUDA 时返回推荐也不代表支持完整 CPU 推理。

## 推理参数

以下为 CLI / Python 的默认值。CLI 参数使用 `--参数名`；HTTP / MCP 的可用字段及归一化见后表。

| 参数 | 默认值 | 含义与限制 |
|---|---|---|
| `nf4` | `None`（自动） | CLI 用 `--nf4` 开启，`--no-nf4` 或 `--bf16` 强制 bf16；`--nf4` 与 `--bf16` 互斥 |
| `resolution` | `None`（自动） | LayerDiff 推理分辨率，正整数 |
| `export_size` | `None`（自动） | 一次性导出方形画布尺寸；`0` 保留推理尺寸，不能为负数。Web / MCP 默认 `0`，放大在拆图完成后按需导出（见下文）；CLI / Python 仍可一次性指定 |
| `resolution_depth` | `None`（自动：<8 GB 取 512，其余 768） | 深度分辨率，正整数；CLI / Python 的 `-1` 跟随输入图（即推理分辨率） |
| `steps` / `depth_steps` | `30` / `-1` | LayerDiff / 深度步数；正整数，深度 `-1` 使用模型默认值 |
| `seed` | `42` | 整数随机种子 |
| `lr_split` | `false` | 左/右拆分（手臂 / 腿 / 鞋 / 眼睛 / 眉毛 / 耳朵。腿和鞋分别按两个清晰分离的轮廓拆分。画面左侧标为 `-r`，右侧标为 `-l`；单腿或轮廓相连时保留原层） |
| `hair_split` | `false` | 头发前后拆分（LaMa 补全） |
| `upscaler` | `off` | 一次性导出超分（字符串枚举，默认关闭）：`off` 关闭；`cugan` Real-CUGAN 保守档 4x；`seedvr2` SeedVR2-3B 一步扩散（任意目标分辨率，慢、显存高）。旧布尔值 `true` 等价 `cugan`。权重需另行下载（见下文模型目录一节）。超分只作用于写 PSD 前的导出部件（推理分辨率 → 导出画布），深度/拆分与查看器预览始终用推理分辨率；权重缺失时任务报错并给出下载指引。Web / MCP 不再在提交时选择超分，改为拆图完成后按需导出时指定（见下文「按需导出」） |
| `tblr_split` | `false` | 兼容开关：同时开启以上两项拆分，单独生效值为两项与 `tblr_split` 的逻辑或 |
| `decode_batch` | `1` | 透明 VAE 每批解码帧数，正整数 |
| `attention` | `auto` | `auto`、`sdpa_flash`、`sdpa_cudnn`、`sage`、`flash` |
| `activation_chunk_size` | `1024` | 激活分块大小，非负整数；`0` 关闭 |
| `low_vram` | `false` | 将 LayerDiff UNet 跳连张量卸载到 CPU；开启时深度去噪也按 8 帧/组调用（输出与整批一致） |
| `frame_microbatch` | `false` | LayerDiff 逐帧处理，必须同时启用 `low_vram`；可能产生数值差异 |
| `vae_on_cpu` | `false` | LayerDiff VAE 用 CPU float32 编解码；要求 `decode_batch=1`、`attention=auto` |
| `group_offload` / `group_offload_blocks` | `false` / `1` | LayerDiff UNet 按组卸载，每组块数为正整数 |
| `compile` | `false` | 编译两个 UNet；生效时关闭激活分块 |
| `no_stage_offload` | `false` | 关闭组件 / 阶段卸载，保留管线在 GPU |
| `vram_limit_gb` | `None` | 进程分配器预算，见下文；有限非负数，单位 GiB |
| `vram_trace` | `false` | 输出阶段显存诊断日志；关闭时仍收集报告 |
| `disable_progressbar` | `false` | 关闭推理进度条；Web 工作线程固定开启此选项 |
| `save_intermediate_images` | `false` | Python 配置名；CLI 对应 `--save_intermediates`，保存图层、深度等中间图 |
| `save_to_psd` | Python `true`，CLI `false` | 导出主 PSD、深度 PSD 及部件 JSON |

`low_vram` 或 `vae_on_cpu` 均与 `compile`、`group_offload`、`no_stage_offload` 冲突；这些组合直接报错。校验发生在 NF4 自动关闭冲突优化之前，因此不能靠 NF4 消除这类错误。`vae_on_cpu` 可以单独开启，不依赖 `low_vram`。三个开关只作用于 LayerDiff 管线（`low_vram` 额外使深度去噪按 8 帧/组调用，输出与整批一致）；开关不会自动改变 NF4 或图层分辨率。

生效的 NF4 会关闭 `compile` 和 `group_offload` 并记录提示。组件 / 阶段卸载仅在 `no_stage_offload`、生效的 `group_offload`、生效的 `compile` 全为假时启用。其他组合未统一禁止，不应假定多个开关叠加就更省显存。

[注意力实现](../seethrough/runtime/attention.py)在可选包缺失或不支持当前输入 / 内核时回退原始 SDPA；OOM 和 CUDA 上下文错误会向上传递。具体优化范围见[低显存模式](low_vram.md)。

## HTTP 与 MCP 参数转换

HTTP 使用 multipart 表单；布尔值只有字符串 `1` 表示真，省略、`0`、`true` 均为假。MCP 接收 JSON 布尔值并转换成 `1` / `0`，保留显式 `false` 和数值 `0`。

| 字段 | HTTP 默认 | 归一化 |
|---|---|---|
| `resolution` | 2048 | 正数先向下取 64 的倍数，再限制到 256–4096 |
| `export_size` | 0 | 正数先向下取 64 的倍数，再限制到 0–8192。Web / MCP 缺省即 `0`（推理尺寸），放大走按需导出；CLI 一次性导出用 Lanczos4 插值（预乘 alpha），4096/8192 每层约 67/268 MB、PSD 可达数 GB，建议 ≥32 GB 内存 |
| `resolution_depth` | 768 | 正数先向下取 64 的倍数，再限制到 256–4096；**`-1` 会变为 256** |
| `steps` | 30 | 限制到 1–200 |
| `depth_steps` | -1 | 限制到 -1–100，`0` 报错 |
| `seed` | 42 | 限制到 0–2147483647 |
| `group_offload_blocks` | 1 | 限制到 1–16 |
| `activation_chunk_size` | 1024 | 必须能解析为非负整数，否则 400 |
| `vram_limit_gb` | 空值 / `None` | 空白表示自动，其他值须为有限非负数，否则 400 |
| `attention` | `auto` | 必须为上述后端之一，否则 400 |

前七个数值字段先执行 `int(float(value))`，无法解析时采用各自默认值。低显存冲突同样在提交时返回 400。HTTP 的 `resolution_depth=-1` 不具备 CLI 的“跟随画布”语义，即使页面选项提供了该值（页面选项已改名为“跟随推理分辨率”）。

HTTP / MCP 可提交的布尔字段为：`nf4`、`low_vram`、`frame_microbatch`、`vae_on_cpu`、`lr_split`、`hair_split`、`tblr_split`、`no_stage_offload`、`group_offload`、`compile`、`vram_trace`。`upscaler` 为字符串枚举（`off`/`cugan`/`seedvr2`，旧值 `1`/`true` 兼容为 `cugan`）。它们不提供 `decode_batch`、模型目录 / 来源、保存开关或进度条参数；Web 解码批次固定为 1。未识别的 HTTP 字段不参与配置。

首页推理分辨率下拉提供常用档位（768 / 1024 / 1280 / 1536 / 2048），右侧 ▲▼ 按钮在 768–2048 之间按 128 步进微调（非常用值在选项中显示为“自定义”），提交后按同一归一化处理；CLI 接受任意正整数分辨率。

## 按需导出（拆图后选择画布与超分）

拆分产物在任务完成时已按推理分辨率落盘（部件 RGBA + 自身深度 + z 序清单 + 推理画布记录），导出画布与超分算法因此与推理完全解耦：提交时只跑推理，任务默认产出**推理分辨率 PSD**；需要放大时在主页任务卡的「项目文件」行（或 MCP `export` 工具）里选择目标画布与超分（off / Real-CUGAN / SeedVR2-3B），按需重建 PSD。超分是原任务的**第四阶段**（推理 → 深度 → 拆分 → 超分），不生成独立任务卡。

- 入口与下载（解耦）：项目行「下载 PSD」按钮**直接下载**——该图完成过超分则下载超分版本 PSD，否则下载推理分辨率原样 PSD，不经队列；「超分」是独立按钮，按所选画布/模型入队（画布选「同推理分辨率」时提示无需超分、不入队）。多图任务另有图片下拉决定作用对象。服务端入口 `POST /api/job/<jid>/export`，JSON 或表单字段 `src`（图片 stem，缺省取第一张）、`export_size`、`upscaler`；`export_size=0` 为「同推理分辨率」哨兵（服务端解析为推理画布边长）。超分任务入同一工作队列（GPU 串行），但**不作为独立任务卡显示**——它只是队列串行的内部载体，进度/错误就地显示在父任务卡项目行（「超分中(阶段)…」/「超分失败: …」），日志写入父任务；MCP 仍可用返回的导出任务 id 经 `status`/`wait` 跟踪
- 超分前后对比：超分完成后主页项目卡出现对比条（前/后缩略图），**直接在新标签页打开对应预览图**（不进图层查看器）；超分部件集仍落盘 `out/stage3_parts/<src>__<尺寸>[_<超分>]/`（含 `frame.json`，支持链式再导出，也可手动开 `parts_only` 查看器逐部件检查）；任务快照新增 `sr` 字段（每张图的超分摘要：尺寸/模型/PSD/预览），刷新后下载按钮与对比条状态保持
- 命名：推理尺寸无超分直接复用 `sample.psd`（noop）；其余为 `sample_<尺寸>[_<超分>].psd`（如 `sample_4096_seedvr2.psd`），互不覆盖
- z 序：导出读取查看器“保存”后的当前顺序；未保存的调整不生效（前端会提示）
- 超分权重缺失时导出请求返回 400 并给出下载指引（主页下拉按 `/api/env` 的 `sr` 可用性预先禁用）；目标不大于推理画布时自动跳过模型、直接 Lanczos 缩放
- 旧任务（无 `frame.json`）放大导出返回明确错误；「下载 PSD」与提交时产出的 PSD 不受影响
- `.stpx` 项目包不含超分状态：导入旧包后需重新超分
- 部件/图层查看器不再提供按需导出面板（超分入口只在主页项目行）；查看器对照模式的右画布为**与选中部件同大小的框**，部件轮廓外的背景按自身（最远）深度值一起染色，不做透明/纯色填充；伪彩使用 **Plasma** 色图（matplotlib 256 级 sRGB 查找表；仅显示，落盘灰度仍为原始值）
- CLI / Python 的一次性 `--export_size` / `--upscaler` 保持不变

## 模型路径与环境变量

[模型解析](../seethrough/model_store.py)规则：显式 `model_dir` > 非空 `SEETHROUGH_MODEL_DIR` > 项目根下 `models/SeeThrough`。CLI / Python 的 `layerdiff_dir`、`depth_dir` 可分别覆盖最终仓库目录；显式覆盖目录不会自动下载，运行时必须存在。相对模型路径按进程当前工作目录解释。

模型来源优先级为显式 `model_source` > 非空 `SEETHROUGH_MODEL_SOURCE` > `auto`，可选 `auto`、`hf`、`modelscope`。仅缺少仓库目录时触发下载，不会仅因目录已存在就验证文件完整性。当前实现中 `auto` **和 `hf`** 都先尝试 Hugging Face，失败后尝试 ModelScope；只有 `modelscope` 限定为单一来源。ModelScope 需要额外安装同名 Python 包。

模型根目录中按精度放置对应的两个 Diffusers 仓库。只需下载实际使用的精度版本，不必一次下载全部四个：

```text
models/SeeThrough/
├── seethroughv0.0.2_layerdiff3d/
├── seethroughv0.0.1_marigold/
├── seethroughv0.0.2_layerdiff3d_nf4/
└── seethroughv0.0.1_marigold_nf4/
```

| 精度 | 图层模型 | 深度模型 |
|---|---|---|
| BF16 | [LayerDiff](https://huggingface.co/layerdifforg/seethroughv0.0.2_layerdiff3d) | [Marigold](https://huggingface.co/24yearsold/seethroughv0.0.1_marigold) |
| NF4 | [LayerDiff NF4](https://huggingface.co/24yearsold/seethroughv0.0.2_layerdiff3d_nf4) | [Marigold NF4](https://huggingface.co/24yearsold/seethroughv0.0.1_marigold_nf4) |

每个目录应保留完整 Diffusers 仓库布局，不能只放一个权重文件。已有模型可通过 `SEETHROUGH_MODEL_DIR` 直接复用。仓库完整性由内置尺寸清单（[seethrough/repo_manifests.json](../seethrough/repo_manifests.json)，逐文件字节数，ModelScope 与 HuggingFace 双平台 API 交叉核对生成）保证：下载脚本与运行前会按清单逐文件比对大小，缺失或不符合时自动清除坏文件并续传补齐（只补差异文件，已完整的文件秒级跳过；按字节大小校验，不做全量 SHA-256——单文件权重 LaMa/Real-CUGAN/SeedVR2 仍是 SHA-256）；无清单的仓库退回「目录非空」判断。git clone（autocrlf 转换行）得到的目录里被转换的文本配置会因大小不符在首次校验时被清除并重新下载，恢复原始字节。LaMa 补全在首次实际调用时下载到模型根目录的 `lama/` 子目录（与 `realcugan/`、`seedvr2/` 同级，`--model-dir` / `SEETHROUGH_MODEL_DIR` 同样生效），使用 [AnimeMangaInpainting 权重](https://huggingface.co/dreMaz/AnimeMangaInpainting)（约 195 MB）；它不存放在上述两个管线仓库中。旧版本曾存放在 torch hub 缓存（`TORCH_HOME` / `XDG_CACHE_HOME` 下的 `hub\checkpoints\`）：运行时仍会识别并原位复用旧位置的有效权重，`tools/download_models.py` 实际执行下载时会自动把旧文件迁移到 `lama/`。懒下载与 [一键下载脚本](../tools/download_models.py) 都支持 `SEETHROUGH_LAMA_URL` 覆盖下载地址（默认从 ModelScope 下载，失败后尝试 hf-mirror，两个入口都校验同一 SHA-256）。

可选的 Real-CUGAN 导出超分权重（`upscaler=cugan`，约 6 MB）放在模型根目录的 `realcugan/up4x-latest-conservative.pth`，用 `download_models.bat` 选项 5 或 `python tools/download_models.py --set sr` 下载（默认 ModelScope 官方镜像，备用 hf-mirror / huggingface.co，下载与加载都校验 SHA-256；`SEETHROUGH_CUGAN_URL` 可覆盖地址）。权重版权归 bilibili（aiLAB），官方仓库未附明确开源许可，仅限个人使用，本仓库不分发；超分代码架构 vendored 自 chaiNNer spandrel（MIT）。超分在部件拆分完成后、写 PSD 前进行（部件级，推理分辨率 → 导出画布）；小于 20×20 的极小部件（如小饰品）不满足 UpCunet4x reflect padding 的输入尺寸要求（固定 19px），自动改走 Lanczos4 4x 回退；深度/拆分与查看器预览用推理分辨率。查看器旧任务的「SR 对比」产物（`#sr`）仍可查看，新任务不再生成对照集。

可选的 SeedVR2-3B 导出超分（`upscaler=seedvr2`）放在模型根目录的 `seedvr2/`：`seedvr2_3b_fp8_e4m3fn.safetensors`（约 3.16 GB，默认档）或 `seedvr2_3b_fp16.safetensors`（约 6.32 GB，全精度档）二选一，加 `ema_vae_fp16.safetensors`（约 478 MB，两档共用）。用 `download_models.bat` 选项 6（FP8）/ 7（FP16）或 `python tools/download_models.py --set seedvr2` / `--set seedvr2-fp16` 下载（默认 ModelScope `Comfy-Org/SeedVR2`，备用 hf-mirror / huggingface.co，下载与加载都校验 SHA-256；`SEETHROUGH_SEEDVR2_URL` 设为仓库裸目录 URL 可整体替换下载链）。推理代码 vendored 自 [not-ski/ComfyUI-SeedVR2](https://github.com/not-ski/ComfyUI-SeedVR2)（MIT，上游 SeedVR 核心为 Apache-2.0，署名链见 [seethrough/vendor/seedvr2/VENDORED.md](../seethrough/vendor/seedvr2/VENDORED.md)），权重取自 ModelScope `Comfy-Org/SeedVR2`（Apache-2.0），本仓库不分发权重。

| 精度档 | dit 体积 | 说明 |
|---|---|---|
| FP8 e4m3（默认） | 约 3.16 GB | 原生 fp8 存储 + bf16 运算；3B 档社区无已知质量问题 |
| FP16 | 约 6.32 GB | 全精度档，画质与 FP8 基本一致、略慢 |
| NVFP4 / INT8 / MXFP8 | — | 镜像上有文件但 vendored 运行时无对应内核，**不支持**，下载器不提供 |

SeedVR2 的运行依赖中，rotary-embedding-torch 与 psutil 不在基础 `requirements.txt` 内（`requirements-sr.txt`，约 1 MB）——按「环境跟着所选模型走」的原则，仅下载了 SeedVR2 权重（download_models 选项 6/7）的用户需要双击 [update_env.bat](../update_env.bat) 安装（幂等可重跑，`--dry-run` 只打印计划）；未装时 WebUI 的 SeedVR2 选项禁用并提示，接口/CLI 选择则直接报可读错误。Real-CUGAN 与其余功能无任何增量依赖。flash_attn / sageattention 仍为可选注意力后端（Windows 无官方轮子，vendored 层缺装/失败自动回退）。

SeedVR2 为一步扩散超分：目标分辨率任意（非固定倍率），DiT 默认全驻留显存（fp8 约 3.4 GB）。超过 1536² 像素的区域自动分块重叠推理（1280 块 + 128 重叠、线性混合防接缝——块尺寸**含两侧重叠**恰为 1536² 预算；tile 取 1536 时内部块可达 1792² 即超预算 37%，8192 导出在该处实测 CUDA/整机内存崩溃；超分子进程在每次请求后清空 CUDA 缓存，防止逐部件形状各异导致的分配器碎片累积），把随 token 数线性增长的注意力激活压回预算内；rope 轴向频率表已按需构建——上游固定按 (1024,128,128) 全表生成（fp32 约 7.9 GiB，与 piece 尺寸无关，本地改为按最大序列长截断 T 轴、典型 ~0.6 GiB，输出逐位不变，`SEETHROUGH_SEEDVR2_ROPE_TIGHT=0` 恢复上游行为）。导出画布上限 8192，但 **SeedVR2 限于 4096**（8192 实测崩溃，UI 与接口均拒绝；超大画布请用 Real-CUGAN 或 Lanczos 缩放）。`SEETHROUGH_SEEDVR2_BLOCK_SWAP` 可设 block-swap 块数，但上游推理循环的收尾会把 DiT 搬回 CPU（单调用/进程设计），与逐层多次调用不兼容，swap>0 暂未验证，谨慎使用。16 GB 卡跑 4096 导出实测见 [docs/low_vram.md](low_vram.md)。超分发生在部件拆分后、PSD 写出前（此时 LayerDiff 与 Marigold 均已卸载，SR 独占显存窗口）。SeedVR2 装载会在主机留下 ~13–15 GB 进程内无法回收的 CUDA/驱动级内存（`del`/`gc`/`empty_cache` 实测回收为 0，每轮再净涨 ~5.5 GB），故默认在 spawn 子进程中运行超分：子进程退出即由 OS 一次性归还全部内存，子进程内 OOM/崩溃只让本次导出报「超分失败」而不拖垮 WebUI 长驻进程（`SEETHROUGH_SEEDVR2_SUBPROCESS=0` 回退进程内加载，仅供调试）。

### 一键安装脚本

[install_env.bat](../install_env.bat) 与 [download_models.bat](../download_models.bat) 配合 [build_bundle.py](../tools/build_bundle.py) 生成的一键包使用（README 有总览）。环境安装脚本按 `nvidia-smi` 的 GPU 型号与驱动版本选择 PyTorch wheel 索引：

| GPU | 驱动 | 轮子索引 |
|---|---|---|
| RTX 50 系 | ≥ 581 | `cu130`（与 [windows-cu130 参考约束](../constraints/windows-cu130.txt) 同一组合） |
| RTX 50 系 | 572 – 580 | `cu128` |
| RTX 40 系 | ≥ 572 | `cu128` |
| RTX 40 系 | 560 – 571 | `cu126` |
| 其他 NVIDIA 卡 | 按驱动分档 | 警告"未验证"后按 ≥572 分 `cu128`/`cu126` |
| 无 NVIDIA 卡 / 驱动 < 560 | — | 报错终止（无 CPU 推理路径） |

决策逻辑在 [tools/cuda_detect.py](../tools/cuda_detect.py)（纯标准库，可单独运行查看结果）；`install_env.bat --cuda 126|128|130` 覆盖自动判断，两个脚本均支持 `--dry-run` 只打印计划。模型下载脚本复用本节的仓库 ID 与目录规则，默认 `modelscope` 源，交互式选择精度（NF4 对 / bf16 对 / 两套 / 仅 LaMa / 仅 Real-CUGAN 超分权重 / 仅 SeedVR2-3B FP8 / 仅 SeedVR2-3B FP16），已存在的仓库自动跳过，可重跑续下。

**全量包（开箱即用，自行构建）**：`build_bundle.py --full` 把 `.venv`（CUDA 12.8 环境）、独立 CPython（包内 `python/`）与 NF4 模型对一并打包（压缩后约 9.9 GiB、解压约 11 GB），解压后直接 `start.bat`。体积原因，该包**不随本仓库分发**，适合 U 盘或局域网拷贝；GitHub 只发布约 20 MB 的轻量包。三点机制：

- **可移植 venv**：包内 `.venv\Scripts\python.exe` 是解释器副本，stdlib 位置由 `pyvenv.cfg` 的 `home=` 决定。`start.bat` 首启（`:fix_home`）把 `home=` 幂等改写为包内 `python/` 的绝对路径，因此解压到任意目录均可运行；轻量包无 `python/` 目录时自动跳过。
- **驱动门禁**：`start.bat` 启动前运行 `tools/cuda_detect.py --check`，把当前解释器已装 torch 的 CUDA 运行时（12.6/12.8/13.0）与 `nvidia-smi` 驱动主版本比对（最低要求 560/572/581）；不匹配给出中文错误与驱动升级指引，未装 torch 时放行。CUDA 运行时随 torch 轮子打包，驱动只需"够新"（前向兼容），因此包内不附带显卡驱动。
- **发行前脱敏**：构建时把 `pyvenv.cfg` 的 `home` 写成占位符，并删除 `.venv\Scripts` 下的控制台脚本与 `activate*`（这些文件写死了构建机的解释器绝对路径，运行时也用不到）；随后流式扫描整个包，一旦发现构建机绝对路径就中止出包。因此全量包不带环境激活脚本——需要额外装包时用 `python -m pip` 或包内 `uv.exe`。
- **解压**：压缩包超过 4 GB，请用 7-Zip 或 WinRAR 解压（Windows 资源管理器自带解压对超大 zip 不可靠）；目标机预留 ≥ 22 GB，解压后可删掉 zip。

### WebUI 环境自检

WebUI 头部自检条展示 Python 解释器（版本/是否 venv）、CUDA（可用性/显卡/版本）与模型仓库就绪状态（按推荐精度判定 NF4 或 bf16 对是否齐全），数据来自 `GET /api/env`（只检查，不触发下载）。缺失仓库时显示琥珀色告警，悬停可见详情与补救方式（首任务自动下载 / `download_models.bat` 预下 / `SEETHROUGH_MODEL_DIR` 指向已有模型）。

| 环境变量 | 使用位置与默认行为 |
|---|---|
| `SEETHROUGH_MODEL_DIR` | 模型根目录；HTTP / MCP 任务使用 Web 服务进程的环境 |
| `SEETHROUGH_MODEL_SOURCE` | 下载源；默认 `auto` |
| `HF_ENDPOINT` | Hugging Face 下载客户端端点，可指定镜像 |
| `SEETHROUGH_LAMA_URL` | LaMa 权重下载地址覆盖；懒下载与 `tools/download_models.py` 生效（默认 ModelScope，备用 hf-mirror） |
| `SEETHROUGH_CUGAN_URL` | Real-CUGAN 超分权重下载地址覆盖（设置后只尝试该地址，不再回退镜像；默认 ModelScope 官方仓库） |
| `SEETHROUGH_SEEDVR2_URL` | SeedVR2 超分权重下载链覆盖（设为仓库裸目录 URL，dit 与 VAE 都按该前缀拼接；默认 ModelScope `Comfy-Org/SeedVR2` → hf-mirror → huggingface） |
| `SEETHROUGH_SEEDVR2_BLOCK_SWAP` | SeedVR2 DiT block-swap 块数（默认 0 全驻留；>0 与逐层多次调用不兼容，见上文超分一节） |
| `SEETHROUGH_SEEDVR2_ROPE_TIGHT` | SeedVR2 rope 频率表 T 轴按需构建（默认 1；0 恢复上游固定 1024 全表行为，仅排查用） |
| `SEETHROUGH_SEEDVR2_KEEP_ON_GPU` | SeedVR2 连续多部件调用时 DiT/VAE 留在 GPU，跳过上游每次调用后的 CPU 搬移（默认 1；0 恢复上游行为，每件多 ~3.6 GB PCIe 往返与主机内存常驻） |
| `SEETHROUGH_SEEDVR2_SUBPROCESS` | SeedVR2 超分是否在 spawn 子进程中运行（默认 1 开）。SeedVR2 加载会留下 ~13–15 GB 进程内无法回收的 CUDA/驱动级主机内存、每轮再净涨 ~5.5 GB，子进程退出才由 OS 一次性归还，且子进程崩溃不拖垮 WebUI；设 `0` 回退进程内加载（旧行为，有累积泄漏风险，仅供调试） |
| `SEETHROUGH_SR_GROUP` | 部件超分是否按「层内并集」进行（默认 0 关，逐部件）。同一层左右拆分出的部件（`-r`/`-l` 后缀，如 `legwear-r/l`）拼进并集画布一次推理再裁回，相邻部件共享同一批超分上下文与 alpha-bleed；并集面积超过各部件面积之和 1.5 倍的分散层（如左右袖）自动回退逐部件。真实任务 A/B（26 部件、2048）：耗时持平、几何逐位一致、接缝侧像素确有变化，但观感未获认可，故默认关闭；设 `1` 启用。`hairf/hairb` 为不同深度层，不受影响 |
| `SEETHROUGH_WMI_GUARD` | Windows WMI fail-fast（默认 1 开）：本机 WMI 服务挂死时 `platform._wmi_query` 会无限阻塞，`psd_tools`/`numpy.testing` 的导入链恰会经 `platform.machine()` 走到，曾导致 start.bat 前置门（cuda_detect 依赖探测）或首次写 PSD 永久卡死；防护把 WMI 查询替换为立即失败，platform 回退环境变量。设 `0` 关闭（诊断 WMI 用）。WMI 间歇性挂死本身是机器问题，重启机器根治 |
| `SEETHROUGH_WEBUI` | MCP 目标地址；默认 `http://127.0.0.1:8765` |
| `SEETHROUGH_MCP_AUTOSTART` | MCP 自动启动；默认开启，仅 `0`、`false`、`False` 关闭 |
| `SEETHROUGH_PYTHON` | 仅 Windows 启动脚本选择 Python 使用，见下文 |
| `SEETHROUGH_VRAM_SUMMARY` | 显存排查开关；`--vram_trace` 开启时额外输出每个阶段边界的 CUDA 分配器分段明细，默认关闭 |
| `PYTORCH_ALLOC_CONF` / `PYTORCH_CUDA_ALLOC_CONF` | 已设置任意一个时，项目不覆盖分配器环境 |

[Windows 启动脚本](../start.bat)先切换到项目根；解释器顺序为项目 `.venv` 下的 Python > `SEETHROUGH_PYTHON` > PATH 中的 `python`。默认启动 Web 并打开浏览器，`cli` 转发 CLI 参数，`mcp` 启动 MCP。Web / CLI 模式会检查并在缺失时安装依赖；MCP 模式跳过此检查。`SEETHROUGH_PYTHON` 不决定 MCP 自动启动 Web 所用解释器：后者固定使用 MCP 自身的 `sys.executable`。

[包元数据](../pyproject.toml)要求 Python ≥ 3.10，提供 `web`（Flask）、`nf4`（bitsandbytes）、`dev` 可选依赖，以及 `seethrough`、`seethrough-web`、`seethrough-mcp` 等命令入口。

[Windows CUDA 参考约束](../constraints/windows-cu130.txt) 固定了一组特定平台的依赖版本，并在文件中给出对应安装命令。它是可选的参考组合，不是所有操作系统、显卡或驱动的通用锁文件，也不是使用项目必须采用的 CUDA 版本。应先根据设备安装兼容的 PyTorch，再选择是否采用这份约束。

## 分配器与预算

[分配器 bootstrap](../seethrough/runtime/bootstrap.py)只在 Windows、尚未导入 `torch` 且两个分配器环境变量都未设置时，写入 `PYTORCH_ALLOC_CONF=max_split_size_mb:128`。嵌入调用必须先执行它，见[Python 示例](api.md#python-引擎)。

[显存预算](../seethrough/runtime/budget.py)的 `None` 在 Windows 使用总显存的 90%，其他平台保留已有设置；`0` 恢复全设备额度；正数按 GiB 设置，上限截为设备总量。此预算作用于 PyTorch 进程分配器，不是整机显存占用上限。预算变化时仅清理空闲缓存，不释放仍存活的权重。

## Web 服务与默认图片

直接启动 `python webui.py` 默认监听 `127.0.0.1:8765`，不打开浏览器；可用 `--host`、`--port`、`--open-browser` / `--no-open-browser`。Web CLI 不接受 `--model_dir`、`--default-image` 等推理或图片配置参数。

[create_app](../seethrough/web/app.py)接受设置字典（小写键优先，也接受大写键）或带同名小写属性的对象：

| 设置 | 默认值 | 行为 |
|---|---|---|
| `project_root` | 源码推导的项目根 | 解析相对输出目录和默认图片路径 |
| `runs_dir` | `project_root/webui_runs` | 可设绝对路径；注入 `JobManager` 时以管理器目录为准 |
| `default_image` | 未设置 | 指定本地 PNG / JPG / JPEG / WebP 文件；无效或文件缺失时不显示 |
| `recommendation` | 延迟计算 | 仅覆盖首页推荐；不改变 `/api/recommend` 返回值 |
| `testing` | `false` | Flask 设置 |

默认图片通过 `create_app({"default_image": "example.png"})` 配置，解析后写入 Flask 的 `DEFAULT_IMAGE`。当前没有默认图片环境变量，也没有内置图片自动发现。`GET /api/default-image` 只读取运营者配置的文件，不接受查询参数指定路径；未配置或文件无效返回 404。

任务完成后可在主界面任务卡下载**项目文件**（`.stpx`，zip 容器：输入图 + 全部产物 + 顺序元数据），或把已有 `.stpx` / `.zip` 通过任务列表上方的“导入项目”按钮恢复为已完成任务（新任务 ID，不重新推理）。部件查看器中调整 z 序后，“导出调整后 PSD”生成一次性新文件，“保存”把顺序写回原项目的 PSD / 深度 PSD / 元数据 / 清单。接口细节见[API](api.md#项目文件stpx)。
