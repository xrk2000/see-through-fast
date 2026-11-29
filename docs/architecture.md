# 开发架构

本文说明应用边界、推理生命周期及维护约定。使用方式见 [README](../README.md)，显存选项见 [低显存模式](low_vram.md)，测量方法与结果见 [基准说明](benchmarks.md)，用户可见变更见 [变更日志](../CHANGELOG.md)。

## 模块职责

| 模块 | 职责 |
|---|---|
| [config](../seethrough/config.py)、[events](../seethrough/events.py)、[errors](../seethrough/errors.py) | 共享配置、提交参数 schema、类型化事件及 CUDA 错误分类；仅依赖标准库 |
| [model_store](../seethrough/model_store.py) | 模型目录与下载来源解析；下载依赖按需导入 |
| [engine](../seethrough/engine.py) | 管理模型缓存、有效配置、显存报告、串行执行及生成器清理 |
| [backend](../seethrough/backend.py)、[builders](../seethrough/builders.py) | 连接真实张量运算与模型构造，落实运行时配置 |
| [stages](../seethrough/stages/)、[exporting](../seethrough/exporting/) | LayerDiff 图层生成、Marigold 深度、部件拆分及 PSD 导出 |
| [runtime](../seethrough/runtime/) | 分配器启动配置、显存预算、组件搬运、注意力路由及显存记录 |
| [cli](../seethrough/cli.py) | 参数解析、批处理、日志及命令行输出 |
| [web](../seethrough/web/) | Flask 应用工厂、任务队列、HTTP 路由、预览和静态资源 |
| [mcp](../seethrough/mcp.py) | 标准库 stdio JSON-RPC 与 WebUI HTTP 客户端；不持有模型 |
| [tools](../tools/) | 通过引擎和运行时接口执行显存基准与注意力对照 |

CLI 与 Web 共用引擎；MCP 通过 HTTP 调用 Web。界面适配层负责输入和结果展示，模型计算归后端与阶段模块，显存和注意力策略归运行时。

[modules](../modules/)、[annotators](../annotators/) 和 [utils](../utils/) 保留模型、checkpoint 所依赖的命名空间，并随 Python 包分发。根目录的 [run_infer.py](../run_infer.py)、[webui.py](../webui.py)、[mcp_server.py](../mcp_server.py) 与 [sage_ab.py](../sage_ab.py) 是兼容入口。扩展功能或注入测试依赖时应修改、替换所属应用模块；例如 MCP 的 HTTP 行为应替换 `seethrough.mcp._http`，避免在根入口建立第二份状态。

## 生命周期与资源所有权

一个批次复用一个 `InferenceEngine`。引擎拥有 LayerDiff、Marigold 缓存，配置影响模型构造时重建缓存；`last_config` 和 `last_memory` 分别记录有效配置与最近一次运行的诊断。

`run()` 接收 `InferenceConfig` 并产生 `InferenceEvent`，执行顺序为图层生成、深度推理、部件拆分与导出。兼容接口 `run_single_staged()` 产生 `(kind, payload)` 元组。嵌入调用可按以下形式管理资源，其中输入和输出由调用方提供：

```python
from contextlib import closing
from seethrough.runtime.bootstrap import configure_allocator

configure_allocator()  # 在任何可能导入 torch 的代码之前调用

from seethrough.config import InferenceConfig
from seethrough.engine import InferenceEngine


def infer(source_path, output_dir):
    result = None
    with InferenceEngine() as engine:
        with closing(engine.run(source_path, output_dir, InferenceConfig())) as events:
            for event in events:
                if event.kind == "stage3":
                    result = event.payload["psd"]
    return result
```

即使提前退出迭代，也必须关闭生成器：这会释放执行锁、清除缓存模型上的任务回调、恢复注意力路由，并保留显存诊断。未完成的运行会清空模型缓存；引擎上下文退出时释放其持有的资源。不要让废弃生成器继续持有中间数组或任务引用。

[create_app](../seethrough/web/app.py) 创建应用和任务管理器；[JobManager](../seethrough/web/jobs.py) 拥有队列、工作线程与引擎。创建应用不会启动工作线程、加载模型或创建运行目录，服务入口负责 `start()` 与 `close()`。

## 延迟导入与启动顺序

导入应用包、配置、事件、模型目录助手、引擎、MCP 或开发工具，不应加载 torch、NumPy、模型权重或 SageAttention。构造引擎也不加载 GPU 后端；第一次执行时才进入后端。Web 需要可选 Flask 依赖，但应用导入和构造不触发推理。

GPU 入口应先完成轻量参数处理，在导入 torch 或间接依赖它的模块前调用 `configure_allocator()`，再进入后端、解析有效显存预算并构建模型。帮助命令应保持轻量。Windows 分配器默认值仅在用户未设置 `PYTORCH_ALLOC_CONF` 或 `PYTORCH_CUDA_ALLOC_CONF`、且尚未导入 torch 时生效；嵌入程序应在进程启动前设置自己的分配器环境。

MCP 不初始化 CUDA。`initialize`、`ping` 和 `tools/list` 不访问 HTTP 或启动服务；实际工具调用才按配置连接或自动启动 WebUI。MCP 的 stdout 保留给协议，诊断写入 stderr。

## 单 GPU 串行与错误恢复

每个 Web 应用通过单个任务队列串行执行推理；引擎另有进程级执行锁，协调 CUDA 使用和共享注意力路由。锁覆盖事件生成器的整个执行生命周期。底层模型构造、阶段函数和独立工具调用方仍需遵守同一串行约定。

进程内锁不协调不同 Python 进程。同一 GPU 上运行 WebUI 任务时，不应并行启动 CLI 推理或基准。普通 OOM 在清理未完成缓存后可以重试；非法显存访问、设备断言等上下文损坏会令引擎或工作线程拒绝后续推理，需要重启进程，不能仅靠清空缓存恢复。

## 结构化进度与日志

[ProgressEvent](../seethrough/events.py) 包含 `stage`、`substage`、`current` 和 `total`。LayerDiff 身体／头部及深度推理通过回调上报实际步数，Web 将其映射为任务进度；部件拆分兼容 `progress_cb`。集成方应消费事件与结果字段，不要解析 tqdm 文本或日志来猜测进度。

应用日志使用 `seethrough` logger 层级。Web 的任务 handler 仅收集当前工作线程的记录，在任务结束时移除，不重定向全局 stdout。显存报告区分整图峰值与分阶段记录；`reserved - allocated` 不能直接解释为碎片大小。报告字段和测量口径见 [基准说明](benchmarks.md)。

## 低显存模式的计算边界

[low_vram](../modules/layerdiffuse/low_vram.py) 只在模型处于 `eval` 且禁用梯度时生效：将 LayerDiff 待消费的跳连张量保存在 CPU，使用时搬回 GPU，保留原有参数、精度和量化状态。训练模式或启用梯度时走原有计算路径。

`frame_microbatch` 是独立的显式选项，要求启用 `low_vram`，仅对帧间独立的空间运算逐帧执行。跨帧注意力与混合仍使用完整帧集合；不要对这些依赖帧关系的运算套用逐帧切分。微批次可能因数值计算路径变化而产生输出差异，不能承诺逐像素一致。[transformer3d](../modules/layerdiffuse/transformer3d.py) 的推理分块设置也会在调用后恢复，避免泄漏到训练行为。

`vae_on_cpu` 单独控制 LayerDiff VAE 的 CPU float32 编解码，要求 `decode_batch=1`、`attention=auto`。这些选项不会自动启用 NF4、降低分辨率或更改 Marigold 策略；与 compile、group offload 或关闭阶段卸载的组合由 [配置校验](../seethrough/config.py) 拒绝。不支持的 FreeU、ControlNet／adapter 残差及 UNet 结构也应明确报错。参数和取舍见 [低显存模式](low_vram.md)。

## 测试与构建

[pyproject.toml](../pyproject.toml) 定义 Python 版本要求、依赖、命令入口与包资源。先在独立环境中安装适合平台的 PyTorch，再安装开发与 Web 依赖；需要 NF4 时另加 `nf4` extra。以下命令在仓库根目录执行：

```console
python -m pip install -e ".[dev,web]"
python -m pytest
python -m unittest discover -s tests -p test_mcp.py -v
python -m unittest discover -s tests -p test_import_boundaries.py -v
node --test tests/test_web_image_selection.cjs
python -m build
```

Python 测试通过真实模块与注入的 fake backend、engine 或 model 验证生命周期、错误恢复、接口及计算边界，不要求真实 GPU 推理。完整套件仍需要 torch、图像处理和 Web 等依赖；前端选择逻辑测试需要 Node.js。导入边界测试在独立 `python -S` 进程执行，避免当前测试进程已导入依赖而掩盖问题。新增用例应断言可观察行为，不从源码抽取函数体执行。

构建产物包含应用包、模型兼容命名空间、Web 模板与静态资源；模型权重、运行输出及测试不参与包发现。发布前检查 wheel 中的页面资源和入口是否完整。平台相关安装约束见 [环境约束](../constraints/windows-cu130.txt)，该文件不是通用锁文件。GPU 正确性与性能对照按 [基准说明](benchmarks.md) 单独执行，不以 CPU 测试通过替代实际测量。
