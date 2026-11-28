# See-through Fast(纯推理 · Live2D 高清分层素材)

从上游 See-through(SIGGRAPH 2026)剥离的**纯推理**项目:单张动漫插画 → 多层透明 PSD(+ 逐层深度 PSD),可直接导入 Live2D 制作 2.5D 模型。
只保留 LayerDiff 3D(图层生成)、Marigold 3D(逐层深度)、LaMa(遮挡补全)三个环节,不依赖 SAM / mmdet / 训练代码 / UI。

**Live2D 用户请直接看这里**:推理分辨率与导出画布已分离——`--resolution` 管质量,`--export_size` 决定输出 PSD 画布(Live2D 标准 1024/2048)。**不带参数即按你的显存自动选好(推荐)**;手动指定 Live2D 2048 画布:

```bat
python run_infer.py --srcp <img或目录> --save_to_psd --export_size 2048
```

自动推荐仍保守选择：16GB 为 1536 推理 + 2048 画布，6/8/12GB 为 768/1024/1280。
高分辨率上限由真实激活峰值、分配器缓存及运行环境共同决定，并非固定为 1536。新增激活分块和 Windows 显存预算，手动提高分辨率前请参考下方实测与诊断。

## 项目结构与开发

应用逻辑已拆入 `seethrough/`：共享配置、推理引擎、三阶段处理、运行时显存策略、导出、WebUI 和 MCP 各自独立。原启动命令和 HTTP/MCP 接口保持兼容；底层模型包保持原导入路径。

- [推理引擎](seethrough/engine.py) 拥有模型缓存和每次运行状态，CLI 与 WebUI 共用。
- [共享配置](seethrough/config.py) 集中校验参数，并保持各入口原来的缺省语义。
- [Web 应用工厂](seethrough/web/app.py) 与 [任务管理器](seethrough/web/jobs.py) 分离；页面资源在包内独立维护。
- [开发架构说明](docs/architecture.md) 包含依赖边界、Python API、测试与可复现基准命令。
- [结构重构验收](docs/structure_validation.md) 记录接口、打包、像素一致性和 GPU 对照结果。

```bat
python -m pytest tests -q
python tools/benchmark_memory.py --srcp image.png --output output_bench/check --resolution 1536 2048 --steps 30 --budget 14 --trace
```

## 目录结构
- [run_infer.py](run_infer.py) CLI / 旧脚本兼容入口，业务实现在应用包
- [webui.py](webui.py) 本地 WebUI 兼容启动入口
- [mcp_server.py](mcp_server.py) 纯标准库 MCP 兼容入口
- `agent.md` AI agent / 自动化使用手册
- `start.bat` 一键启动(WebUI / CLI / MCP)
- `modules/layerdiffuse/` LayerDiff 3D 管线(跨帧 UNet + 透明 VAE)
- `modules/marigold/` Marigold 3D 深度管线
- `annotators/lama_inpainter/` LaMa 补全(AnimeMangaInpainting large)
- `utils/` 裁剪版工具(cv / io / torch / torchcv)
- `models/` 模型权重(联接或首次运行自动下载,不入库)
- `output/`、`output_2048/`、`output_nf4/` 示例产物(同一输入:1280 bf16 / 2048 bf16 / 1280 NF4)
- `output_bench/` 显存基准产物与结果(bench_results.json)
- `webui_runs/` WebUI 任务产物(每次任务一个子目录)

## 环境
任一装有 PyTorch(GPU 版)的 Python 3.10-3.12 均可,按 `requirements.txt` 安装依赖:

```bat
pip install -r requirements.txt
```

已在 Windows + torch 2.10+cu130 / diffusers 0.39 / transformers 4.57 / bitsandbytes / psd-tools 环境验证。

## 模型
模型目录按以下顺序解析(全局生效,CLI 与 WebUI 一致):
1. `--model_dir` 参数(WebUI 无此参数,走后两级)
2. 环境变量 `SEETHROUGH_MODEL_DIR`
3. 项目内 `models/SeeThrough/`(**不存在所需仓库时自动下载**)

下载源可选(`--model_source` / 环境变量 `SEETHROUGH_MODEL_SOURCE`):
- `auto`(默认):先 HuggingFace,失败自动换 ModelScope 兜底
- `hf`:HuggingFace 直连(国内可用环境变量 `HF_ENDPOINT=https://hf-mirror.com` 镜像加速)
- `modelscope`:魔搭 ModelScope 直连(需 `pip install modelscope`)

目录内应有 diffusers 仓库格式(自动下载时无需手动准备):
- `seethroughv0.0.2_layerdiff3d`(bf16,[HF](https://huggingface.co/layerdifforg/seethroughv0.0.2_layerdiff3d) / [ModelScope](https://modelscope.cn/models/ljsabc/seethroughv0.0.2_layerdiff3d))
- `seethroughv0.0.1_marigold`(bf16,[HF](https://huggingface.co/24yearsold/seethroughv0.0.1_marigold) / [ModelScope](https://modelscope.cn/models/ljsabc/seethroughv0.0.1_marigold))
- `seethroughv0.0.2_layerdiff3d_nf4` / `seethroughv0.0.1_marigold_nf4`(`--nf4` 用,HF 24yearsold 同名仓库 / ModelScope `ljsabc/` 同名镜像)

已有现成模型(如 ComfyUI 内)可做目录联接,免重新下载(Windows):

```bat
mklink /J models\SeeThrough <你的模型目录,如 ComfyUI 安装目录下的 models\SeeThrough>
```

LaMa 补全权重首次使用时自动下载(torch hub 缓存)。也可用 `--layerdiff_dir` / `--depth_dir` 直接指定两个仓库路径。

## 用法(在项目根目录运行)
```bat
:: 零思考模式:全部按显存自动(推荐配置见下方 [auto] 输出)
python run_infer.py --srcp <img或目录> --save_to_psd

:: Live2D 高清导出；推理分辨率默认按显存保守推荐
python run_infer.py --srcp <img或目录> --save_to_psd --export_size 2048

:: 快速预览:768 推理(1.5 分钟一张)
python run_infer.py --srcp <img或目录> --save_to_psd --nf4 --resolution 768

:: 左右拆分 + 头发前后拆分(图层更多,Live2D 常用)
python run_infer.py --srcp <img或目录> --save_to_psd --export_size 2048 --tblr_split

:: 机器可读结果(agent/脚本):写 <output>/results.json 并打印 [json] 路径行
python run_infer.py --srcp <img或目录> --save_to_psd --json
```

**一键启动**:双击 `start.bat`(或命令行 `start.bat` / `start.bat cli <args>` / `start.bat mcp`):
自动选 Python(`.venv` > `SEETHROUGH_PYTHON` 环境变量 > PATH)、依赖缺失自动安装、启动 WebUI。

**AI agent / 自动化**:见 [agent.md](agent.md)——WebUI HTTP API、CLI `--json`、MCP 服务器
(`python mcp_server.py`,stdio 协议,零第三方依赖)三种接入方式与硬性约束都在里面。

## 显存与速度

默认启用 `activation_chunk_size=1024`，将空间 FFN 和跨帧 Transformer 的独立空间位置分块计算；每块仍保留完整图层序列。VAE、UNet 按编码／去噪／解码阶段驻留，文本缓存不保留计算图。模型权重和采样算法不变，分块可能带来小幅浮点差异。

以下是 RTX 5080 16GB、torch 2.10.0+cu130、diffusers 0.39.0、bitsandbytes 0.50.0 的实测。模型 NF4、注意力 auto、种子 42、导出 2048、深度 768/4 步；每个进程使用 **14 GiB 分配预算**。GiB 为 2³⁰ 字节。完整逐阶段数据由 `tools/benchmark_memory.py` 在你本机生成（`output_bench/` 目录，本地运行产物，不随仓库分发）。

| 配置 | LayerDiff 步数 | 全图峰值 allocated | 全图峰值 reserved | 含加载和 PSD 导出耗时 |
|---|---:|---:|---:|---:|
| 优化前 1536，同一测试图 | 30 | 8.37 GiB | 13.74 GiB | 298 秒 |
| 激活／生命周期优化后 1536，同一测试图，原生默认分配器 | 30 | 7.20 GiB | 12.11 GiB | 302 秒 |
| 优化后 1792，原生默认分配器 | 30 | 8.86 GiB | 12.74 GiB | 432 秒 |
| 最终配置 2048，限制大块拆分 | 30 | 10.80 GiB | 14.00 GiB | 638 秒 |

1536 的完整输出均为相同的 14 个 PSD 部件，名称与顺序一致，逐层 alpha 区域 IoU 最低为 0.9943；这不表示逐像素完全相同。1792 使用同一测试图，2048 使用另一张约尔图片。1536 对照尚未启用拆分阈值，用于隔离激活优化收益；完整条件和连续任务见报告。

旧版“批量每张仅约 2GB”的统计在多个阶段重置峰值后只读到了后半程，已修正。旧版“16GB 硬上限是 1536”的结论也不再适用：原始代码在 14 GiB 预算下，1792 单步探测已能完成，峰值 allocated 10.32 GiB、reserved 13.54 GiB。不能把这项结果算成分块的收益，也不能用它替代正常 30 步验证。

### 显存预算与高分辨率

Windows 默认将本进程 PyTorch 分配器预算设为总显存的 **90%**，为驱动和桌面留余量，减少缓存增长到物理显存边界后发生共享内存慢跑的风险。Linux 等系统默认保持原预算。显式 `--vram_limit_gb` 使用 GiB，`0` 取消限额；预算不控制其他进程或 CUDA 库在 PyTorch 分配器以外的分配。

```bat
:: 16GB 卡高分辨率验证；保留默认 NF4、分块和阶段卸载
python run_infer.py --srcp image.png --nf4 --resolution 1792 --export_size 2048 --vram_limit_gb 14 --vram_trace --save_to_psd --json

:: 分块对照；0 关闭激活分块（仍保留其他优化）
python run_infer.py --srcp image.png --nf4 --resolution 1536 --activation_chunk_size 0 --vram_trace --save_to_psd
```

12GB 显卡的可用容量还受桌面和其他程序影响。在 16GB 卡上设置 12 GiB 限额只能验证分配器预算，不能代替真实 12GB 显卡测试。自动推荐保持保守值；需要更高分辨率时手动选择，查看本机报告。

### NF4 低显存模式（可选）

8GB 质量优先可先尝试 `--nf4 --low_vram --resolution 1536`：仅把待用跳连放到 CPU，不改变权重、分辨率或步数。本次 16GB 卡的 7 GiB 预算测试中，1536/30 步峰值从 7.24 降至 **6.66 GiB**，24 个阶段一图层及最终 17 个 PSD 部件逐像素一致；这不等同于真实 8GB 显卡的普适保证。

```bat
python run_infer.py --srcp image.png --nf4 --low_vram --resolution 1536 --export_size 2048 --steps 30 --resolution_depth 768 --save_to_psd --json
```

需要更低峰值时可加 `--frame_microbatch`（本例 5.74 GiB，但有细微输出差异）；`--vae_on_cpu` 是较慢且耗系统内存的编解码兜底。三个选项默认关闭，WebUI 高级选项与 HTTP/MCP 也支持。Marigold 策略保持不变。当前仍不承诺 8GB 上的 2048 完整运行，详见 [低显存模式与验证边界](docs/low_vram.md)。

### 如何区分峰值和碎片

每张图保存 `<图名>_memory.json`；CLI `--json` 中的 `peak_gb` 是整张图所有阶段的最大 allocated，`memory` 包含全部阶段。WebUI 任务详情和 MCP 状态返回同一份报告。

- `allocated_bytes` 是仍被张量引用的分配量，峰值较高时优先减少激活或模型同时驻留。
- `reserved_bytes` 是分配器持有的内存，包含活跃张量及可复用缓存；`reserved - allocated` 不能全部算作碎片。
- native 分配器报告 `inactive_split_bytes`，用于辅助识别被切分且当前未使用的块；它不能反映驱动和其他进程占用。
- 更换分辨率、冷启动和连续推理都应分别检查。`empty_cache()` 不能释放仍有引用的张量，不应在每个去噪步或 block 后调用。

本机 `expandable_segments` 实测不支持。2048 的 30 步测试曾在 allocated 8.24 GiB、不可释放分块约 4.79 GiB 时 OOM；限制大块拆分后完整通过。因此 Windows 独立入口在 **torch 导入前** 默认设置 `max_split_size_mb:128`，不覆盖用户已有的 `PYTORCH_ALLOC_CONF` 或 `PYTORCH_CUDA_ALLOC_CONF`（包括空值）。嵌入已有 torch 进程时请自行在进程启动前设置；修改配置后需要重启进程。该阈值在本项目测量后采用，不是所有模型的通用推荐。

要点：推理分辨率与导出画布分离，导出 2048 不等于推理 2048。提高 `--steps` 会增加耗时；提高分辨率会改变采样轨迹与小部件提取结果。`--no_stage_offload` 会让更多权重同时留在 GPU，适用于显存充裕且已验证的配置。

## WebUI

双击 [start.bat](start.bat) 会在服务启动后自动打开默认浏览器。`start.bat --port 9000` 会打开对应端口；不需要自动打开时使用 `start.bat --no-open-browser`。CLI 和 MCP 模式不打开浏览器。

```bat
python webui.py --port 8765 --open-browser
```
直接使用 Python 启动时，省略 `--open-browser` 可仅启动服务。默认页面地址为 `http://127.0.0.1:8765`：
- 页面默认配置即**按显存自动选择的推荐值**(推理分辨率 / 导出画布 / NF4,服务端渲染,无 JS 依赖),可手动修改
- 多图上传 → 单 GPU 队列串行推理,实时显示阶段与进度、日志
- 参数:推理分辨率(质量)、导出画布(Live2D 1024/2048)、深度分辨率、步数、种子、NF4、左右拆分、注意力后端
- **三阶段依次执行**(LayerDiff 图层 → Marigold 深度 → 拆分导出 PSD),每阶段完成即时展示中间结果:
  阶段1 = 整页重建图 + 图层缩略图总览 + **图层查看器**,阶段2 = 深度拼板,阶段3 = 最终合成预览与下载
- **图层查看器**:阶段1 每个图层按画布原始分辨率落盘(`out/stage1_layers/<图名>/`),
  入口在结果卡"图层查看器"链接;支持逐层显隐、单独看、按插入序叠加、缩放与整页重建对照
  (查看器叠加顺序为模型插入序,精确 z 序以任务完成后的 PSD 为准;单层文件约 1-6MB/张,
  24 层每任务最多 +30-100MB 磁盘)
- **深度对照**:阶段2 将原始深度按层落盘(`out/stage2_depths/<图名>/`,灰度约 50-300KB/张),
  查看器切换"对照模式"后左彩色层、右深度图同步缩放对齐,支持原始灰度 / 拉伸 / turbo 伪彩显示
  (落盘为未拉伸的原始深度值,层间可比);结果卡"深度对照"链接直达对照模式
- **阶段3 子进度与拆分产物**:阶段3 拆分各步(收集部件 / 左右拆分 / 头发前后拆分(LaMa) /
  鼻嘴还原 / 深度序计算)实时上报进度;最终 z 序部件按 PSD 图层序落盘
  (`out/stage3_parts/<图名>/`,RGBA + 自身深度裁剪),"部件查看器(z 序)"入口可按真实
  叠放序逐层检视(行内含 depth_median,支持对照模式);`stage3_<图名>_zorder.txt` 为
  人读 z 序清单。头发前后拆分预览仅在使用合并 `hair` tag 的模型输出(v2 式)时出现
- **手动调整图层顺序**:部件查看器(z 序)内每层可 ↑↓ 上移/下移(列表自上而下 = 自远及近),
  合成预览实时反映新顺序;点"导出调整后 PSD"按当前顺序重排导出为
  `stage3_<图名>_adjusted.psd`(2048 导出画布,原图层不覆盖)
- 完成后在线预览合成图与图层缩略图总览,一键下载 PSD / 深度 PSD / JSON
- 高级选项提供激活分块大小、显存诊断及显存预算（空白自动，0 不限）；结果卡显示实际峰值。
- 普通 OOM 会清理未完成的管线并允许后续任务重新加载；非法内存访问等 CUDA 上下文错误会暂停队列并提示重启服务。
- 产物在 `webui_runs/<任务id>/out/`

说明:
- **模型常驻复用**:同配置的后续任务跳过模型加载(首个任务含加载 ~40-90s,之后秒级启动);
  切换 NF4/bf16 等构建配置时自动重建管线。
- 单 GPU 串行,任务按提交顺序排队;不要同时启动多个服务进程(会各自占一份显存)。

## 参数说明
| 参数 | 默认 | 说明 |
|---|---|---|
| `--srcp` | 必填 | 输入图片或目录 |
| `--output` | `output` | 输出目录 |
| `--model_dir` | **自动** | 模型根目录;解析链:`--model_dir` > `SEETHROUGH_MODEL_DIR` > `models/SeeThrough`(缺失自动从 HF 下载) |
| `--resolution` | **自动** | 推理分辨率(质量用);按显存自动:6GB→768,8GB→1024,12GB→1280,16GB→1536,24GB+→2048 |
| `--export_size` | **自动** | 导出 PSD 画布(Live2D 标准 1024/2048);0=同推理分辨率;按显存自动:8GB→1024,12GB+→2048 |
| `--resolution_depth` | 768 | 深度模型分辨率(-1 跟随画布/输入图尺寸) |
| `--steps` / `--depth_steps` | 30 / -1 | 两模型去噪步数(-1 用模型默认 4 步) |
| `--tblr_split` | 关 | 左右拆分 + 头发前后拆分 |
| `--nf4` | **自动** | NF4 预量化模型(`--nf4` / `--no-nf4`);当前默认 16GB 及以下开启 |
| `--decode_batch` | 1 | 透明 VAE 解码分批帧数(1=逐帧,最快且峰值最低) |
| `--activation_chunk_size` | 1024 | 推理激活分块上限；0 关闭，尾块和多图层均保留完整交互 |
| `--vram_trace` | 关 | 分阶段打印 allocated/reserved 峰值；每张图始终保存完整 JSON 统计 |
| `--vram_limit_gb` | Windows 自动 90% | 本进程分配器预算(GiB)，0 取消；其他系统缺省保持原设置 |
| `--group_offload` | 关 | UNet 按 block 流式换入换出(慢 2-3 倍;与 --nf4 不兼容会自动忽略;分块修复后基本无需) |
| `--group_offload_blocks` | 1 | group offload 粒度,越大越快、越吃显存 |
| `--no_stage_offload` | 关 | 关闭阶段间闲置管线卸载(批量跑图且显存充裕时用) |
| `--save_intermediates` | 关 | 保留中间图层/深度 PNG(上游兼容布局) |
| `--compile` | 关 | 编译两个 UNet；与 NF4 互斥，启用时关闭动态激活分块与组件卸载并打印说明 |
| `--attention` | auto | 注意力后端,见下节;运行时接管,切换无需重建模型 |

## 注意力后端
`--attention` / WebUI 下拉框可选,运行时接管 SDPA 调用,带回退保护与调用统计(日志 `[attn]` 行):

| 后端 | 说明 |
|---|---|
| `auto`(默认) | 不接管,SDPA 自动调度:按张量形状选择 cuDNN / mem-efficient 等内置 kernel(**推荐**) |
| `sdpa_flash` / `sdpa_cudnn` | 强制 SDPA 单一后端;不支持时逐调用自动回退 |
| `sage` | SageAttention(INT8 QK 量化),需 sageattention 包 |
| `flash` | FlashAttention(flash_attn=FA2 / flash_attn_interface=FA3);未安装时警告并回退 auto |

FA2 安装说明(可选):Windows 预编译轮子来源 [ussoewwin/Flash-Attention-2_for_Windows](https://huggingface.co/ussoewwin/Flash-Attention-2_for_Windows),
需匹配 torch / CUDA / Python 版本;`_wheels/` 内备份了一个 torch2.10+cu130+cp312 的轮子,**仅在同版本环境可用,不属于发布内容**。
WebUI 下拉的"(已装/未装)"按当前环境自动探测,未装时选择会被安全回退到 auto。

旧机实测(4080 SUPER 32GB,NF4@768/30 步):auto 60.3s ≈ **flash 60.8s**(FA2) > sdpa_cudnn 64.9s > sage 67.7s——
**auto 与 FA2 持平,默认保持 auto 即可**。注意:Windows 版 torch 2.10 未编译内置 flash kernel
("not compiled with flash attention"),auto 实际走 cuDNN / mem-efficient;`sdpa_flash` 会全部回退。
数值验证:FA2 与 SDPA 对 fp32 参照的偏差相同(bf16 0.0255,fp16 0.0031)。可用 `sage_ab.py` 复测。

## 输出说明
- `<图名>.psd` — RGBA 语义图层(身体 13 部位 + 头部 11 部位;`--tblr_split` 后眼睛/耳朵/手套拆左右、头发拆前后),画布 = `--export_size`
- `<图名>_depth.psd` — 逐层灰度深度(视差 / Live2D 排序用)
- `<图名>.psd.json` — 元数据
- `<图名>_memory.json` — 整图和各阶段的显存统计、预算与运行配置

## NF4 低显存模式
- 使用 `*_nf4` 预量化仓库(unet / text_encoder 为 bnb 4bit,`bnb_4bit_compute_dtype=bfloat16`),
  vae / trans_vae 保持 bf16;非量化参数加载时即以 bf16 实例化(`torch_dtype`,与上游
  `inference/scripts/inference_psd_quantized.py` 一致),并显式 `.to('cuda')`。
- **兼容性**:NF4 依赖 bitsandbytes;主流 NVIDIA RTX 20/30/40/50 系都能用
  (RTX 50 系较新,需要 bitsandbytes ≥ 0.45,本项目 requirements 已要求)。个别老卡
  (Maxwell/GTX 900 系及更早)或驱动异常可能不支持——**程序每次启用 NF4 前会做一次 1 秒探测**
  (真建一个 4bit 层跑前向):自动档探测失败会回退 bf16 并提示;手动 `--nf4` 失败会明确报错
  而不是崩溃。WebUI 默认勾选也会按探测结果自动取消。
- NF4 主要减少权重占用，高分辨率下仍需控制激活和分配器缓存。具体容量和耗时请使用上方修正后的整图统计。
- 量化会使个别边缘小层(如 footwear)偶发低于提取阈值被略过,合成结果视觉无差异。
- `--nf4` 与 `--group_offload` 不兼容(diffusers 钩子搬运 4bit 权重会触发非法内存访问),自动忽略后者。

## 相对上游的改动
1. 三阶段内存直通,中间 PNG 读写全部省去(`--save_intermediates` 可选保留)
2. 阶段间卸载闲置管线，阶段内按编码／去噪／解码搬运组件；文本编码后卸载编码器
3. VAE 编解码分块:透明 VAE 逐帧解码、Marigold 4 帧编码 / 2 帧深度解码
   ——此前曾尝试更大批(24 帧/8 帧),实测激活峰值 +13GB 而速度无收益,已回退并留 `--decode_batch` 可调
4. 空间 FFN／跨帧激活分块；透明解码去除恒等增广复制，及时释放已用张量
5. LaMa 保持 fp32；tf32 开启；整图峰值不受子阶段 reset 影响，失败也保存诊断
6. **未改动**:头部阶段全分辨率两次推理(上游设计)、V2 空帧占位(帧栈组织与训练一致)
7. **借鉴 ComfyUI-See-through 节点**:NF4 支持、头部 bbox 空守卫、LaMa 失败回退 OpenCV 补全、
   空 mask 深度中位数守卫、v2 拆分眼睛前置深度微调;NF4 构建写法与上游量化脚本对齐
8. V3 头部裁剪为头饰留出上下文：脸部框左右各扩展 50% 宽度、上方扩展 50% 高度、下方扩展 20% 高度，各边独立限制在原图内。修复贴边时扩展量被压缩以及回贴尺寸取整问题；头部输入范围改变，因此头部图层预测可能与旧版不同。日志中的 `[head] source crop xyxy` 可用于定位裁剪范围。

## 已知限制
- 实测基于 RTX 5080 16GB（测试图与逐阶段数据为本地基准产物）。不同 torch/diffusers 版本的激活显存与速度会有出入,
  换卡后建议先跑一张看 `[vram] peak` 校准。
- 高分辨率会改变采样轨迹(隐空间形状不同),同一图不同分辨率的分解结果不完全相同;Live2D 用图
  建议对 PSD 与原图核对一遍小物件。
- `--compile` 与 `--nf4` 互斥;Windows 上需要 triton。
