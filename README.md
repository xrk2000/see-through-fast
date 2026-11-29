# See-through Fast

将单张动漫角色插画分解为透明图层与逐层深度图，并导出 PSD，供图像编辑、Live2D 素材整理和 2.5D 制作使用。

项目基于 [See-through](https://github.com/shitagaki-lab/see-through) 的推理流程，提供独立 CLI、WebUI 和 MCP 接口，不依赖 ComfyUI。导出的图层是后续制作素材，不包含 Live2D 绑定或动画。

## 功能

- 通过 LayerDiff 生成头发、五官、服装和饰品等语义图层。
- 通过 Marigold 估计逐层深度，生成带排序的 RGBA PSD 和深度 PSD。
- WebUI 支持多图队列、分阶段预览、图层查看、手动调序和下载。
- 支持 NF4、阶段卸载、激活分块，以及可选的 CPU 跳连卸载和逐帧运算。
- 提供 JSON 输出、Python 应用接口和标准库实现的 MCP 适配器。

## 环境准备

- Python 3.10 或更高版本；所选 PyTorch、Diffusers 和可选后端还需要支持该 Python 版本。
- NVIDIA CUDA 显卡、兼容的驱动与 CUDA 版 PyTorch。当前完整推理流程没有 CPU-only 或 MPS 后端。
- 使用 NF4 时需要可用的 bitsandbytes 内核。所需显存取决于模型精度、分辨率和内存策略，见 [低显存部署](docs/low_vram.md)。

### 一键部署（Windows，推荐）

仓库提供两档自包含分发包，均无需目标机预装 Python：

| 档位 | 生成命令 | 体积 | 适用 |
|---|---|---|---|
| 轻量包 | `python tools/build_bundle.py` | ~20 MB | 自行装环境；三步双击，CUDA 版本按本机显卡自动选 |
| 全量包 | `python tools/build_bundle.py --full --venv <装好的cu128环境>` | ~10 GB | 开箱即用：内置 cu128 环境 + NF4 模型对，解压后只双击 `start.bat` |

轻量包：把 zip 发给目标机器，解压后三步双击：

| 步骤 | 脚本 | 作用 |
|---|---|---|
| 1 | [install_env.bat](install_env.bat) | 用内置 uv 创建 `.venv`，按显卡/驱动自动选择 CUDA 轮子（40 系 cu126/128、50 系 cu128/130），装 torch + 全部依赖并自检 |
| 2 | [download_models.bat](download_models.bat) | 交互式选择模型精度（NF4 5.4 GB / bf16 12.8 GB / 都下 17.8 GB），ModelScope 下载，默认附带 LaMa 权重 |
| 3 | [start.bat](start.bat) | 启动 WebUI（自动打开浏览器） |

全量包：解压后直接双击 `start.bat`。内置的 CUDA 运行时选 **cu128**——40/50 系通吃：CUDA 12.8 起支持 50 系（Blackwell），40 系原生兼容，唯一要求是 **NVIDIA 驱动 ≥ 572.16**（50 系在该驱动以下本就无法工作）。`start.bat` 首启会自动把环境指到包内解释器（解压到任意目录可用），并检查驱动与 torch 的 CUDA 运行时是否匹配；不匹配时给出中文指引。包内不附带显卡驱动：CUDA 运行时已随 torch 轮子打包，驱动只需"够新"（前向兼容），过旧时按提示到 [NVIDIA 驱动页](https://www.nvidia.com/drivers) 升级即可。

全量包压缩后约 **9.9 GiB（10.7 GB）**，解压后约 **11 GB**，建议用 U 盘 / 局域网分发，目标机预留 ≥ 22 GB（解压后删掉 zip 可降到 ≥ 12 GB）。文件超过 4 GB，请用 [7-Zip](https://www.7-zip.org/) 或 WinRAR 解压——Windows 资源管理器自带的解压对这类大包不可靠。

两个安装脚本都支持 `--dry-run` 只打印计划；`install_env.bat --cuda 126|128|130` 可手动指定 CUDA 版本。完整指引见包内 [快速开始.md](快速开始.md)。

### 手动安装

建议使用独立虚拟环境：

```sh
git clone https://github.com/xrk2000/see-through-fast.git
cd see-through-fast
python -m venv .venv
```

按终端类型激活环境：

| 终端 | 命令 |
|---|---|
| Windows CMD | `.venv\Scripts\activate.bat` |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Linux shell | `source .venv/bin/activate` |

先按照 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 安装与设备匹配的 `torch` 和 `torchvision`，再安装项目依赖：

```sh
python -m pip install -r requirements.txt
```

不要直接套用其他机器的 CUDA 安装命令。具体参数、环境变量及参考约束文件见 [配置说明](docs/configuration.md)。

## 启动 WebUI

```sh
python webui.py --open-browser
```

服务默认监听 `http://127.0.0.1:8765`。启动后选择图片、检查推理参数，再提交任务。模型首次加载和下载可能需要较长时间。

Windows 用户也可以双击 [start.bat](start.bat)，启动成功后会自动打开浏览器。启动器依次选择项目虚拟环境、`SEETHROUGH_PYTHON`、PATH 中的 Python；依赖检查失败时会尝试安装 [requirements.txt](requirements.txt)。

```bat
start.bat --port 9000
start.bat --no-open-browser
```

任务按队列串行执行。不要同时启动多个推理进程争用同一张显卡。

## 命令行推理

在项目根目录运行，将 `image.png` 替换为输入图片路径：

```sh
python run_infer.py --srcp image.png --save_to_psd --json
```

未指定精度和尺寸时，CLI 使用保守的显存推荐配置。目录输入会按批次处理：

```sh
python run_infer.py --srcp images --output output --nf4 --low_vram --resolution 1536 --export_size 2048 --steps 30 --save_to_psd --json
```

这是一组手动配置示例，不代表所有显卡都能运行。`resolution` 控制推理尺寸，`export_size` 控制导出画布；放大导出尺寸不等于提高推理细节。完整选项可通过 `python run_infer.py --help` 或 [配置说明](docs/configuration.md) 查看。

## 模型与输出

所需模型仓库缺失时会尝试下载。默认模型根目录为 `models/SeeThrough`；可通过 `SEETHROUGH_MODEL_DIR` 或 CLI 的 `--model_dir` 使用已有模型。权重不随本仓库分发，模型来源与目录布局见 [配置说明](docs/configuration.md)。

- CLI 默认写入 `output`；加 `--save_to_psd` 导出 RGBA PSD、深度 PSD 和部件元数据。
- `--json` 写入整批结果；每张图保存显存诊断，便于定位 OOM。
- WebUI 任务保存在 `webui_runs`，并提供预览、图层查看器和产物下载入口。
- 模型、任务图片、生成结果和安装缓存是运行数据，不纳入 Git 提交。

## 文档

| 文档 | 内容 |
|---|---|
| [配置说明](docs/configuration.md) | 参数、默认值、环境变量、模型位置和选项冲突 |
| [低显存部署](docs/low_vram.md) | NF4、卸载策略、质量与资源取舍、OOM 排查 |
| [接口说明](docs/api.md) | Python、HTTP、MCP 与自动化调用 |
| [架构与开发](docs/architecture.md) | 模块职责、资源生命周期、测试和打包 |
| [性能基准](docs/benchmarks.md) | 独立列出的测试环境、测量结果和验证边界 |
| [更新记录](CHANGELOG.md) | 面向使用者的功能变化 |

自动化工具可从 [Agent 使用入口](agent.md) 开始。

## 使用边界

分层包含模型生成和遮挡补全，不是对原图的逐像素无损裁切。小部件、透明边缘和遮挡区域可能需要人工修正；更高分辨率或更多步数也不保证每张图都更好。

显存自动推荐是起点，不是容量保证或分辨率上限。`vae_on_cpu` 仅把图像编解码放到 CPU，去噪仍需要 CUDA，并会增加系统内存和时间开销。

WebUI 用于本地工作流，当前没有内置身份认证。默认保留回环地址监听；确需跨机器访问时，应在部署层提供访问控制。

## 官方示例

[examples/](examples/) 提供可直接用于试跑的示例图片：WebUI 输入卡底部的缩略图点击即选为输入图，也可作为 CLI 的 `--srcp` 输入。

| 文件 | 说明 |
|---|---|
| [maid_whale_girl.png](examples/maid_whale_girl.png) | 女仆装鲸鱼娘全身像，长发丝、头饰、围裙与尾巴遮挡关系复杂（1152×2048） |
| [test_image.png](examples/test_image.png)、[test_image1.png](examples/test_image1.png) 至 [test_image4.png](examples/test_image4.png) | 上游 See-through 项目的标准示例输入（928×1232） |

示例图片协议：鲸鱼娘形象基于上善无形原创角色二创（源 [b23.tv/3dNz55h](https://b23.tv/3dNz55h)），依 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 非商业使用，二创同协议授权；其余示例图来自上游 [See-through](https://github.com/shitagaki-lab/see-through) 仓库，按其仓库条款使用。

## 来源与致谢

- [See-through](https://github.com/shitagaki-lab/see-through)：模型与基础方法。
- [ComfyUI-See-through](https://github.com/jtydhr88/ComfyUI-See-through)：参考的集成与推理优化实现。

## 许可证

本项目以 **Apache License 2.0** 发布，全文见 [LICENSE](LICENSE)。可自由使用、修改和再分发（含商用），须保留版权与许可声明。

本项目衍生于同样采用 Apache-2.0 的 [See-through](https://github.com/shitagaki-lab/see-through)，其许可原文一并随附于 [LICENSE-See-through.txt](LICENSE-See-through.txt)（分发源码或一键包时须保留）。

模型权重的使用条件以各模型仓库的许可证与声明为准；示例图片来源见上节。
