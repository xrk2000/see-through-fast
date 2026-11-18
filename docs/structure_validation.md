# 项目结构重构验收

日期：2026-11-18。范围：See-through Fast 应用层结构重构；保留已验证的显存优化和模型计算。

## 已完成的拆分

| 原职责 | 当前归属 | 实际收益 |
|---|---|---|
| 参数与模式校验 | [config.py](../seethrough/config.py) | CLI、HTTP 和 MCP 共用定义，仍区分未指定、False 和 0 |
| 模型缓存与运行清理 | [engine.py](../seethrough/engine.py) | 每个引擎持有自己的缓存、配置和报告；显式关闭、取消及损坏保护 |
| 真实图像／GPU 调用 | [backend.py](../seethrough/backend.py) 与三阶段模块 | 引擎可注入 fake backend，导入和构造不加载 CUDA |
| 模型目录与下载 | [model_store.py](../seethrough/model_store.py) | 保留目录及来源优先级，下载库延迟导入 |
| 显存与注意力策略 | [runtime 包](../seethrough/runtime/) | 启动配置、预算、搬运、统计与注意力分别维护；旧路径转发兼容 |
| WebUI | [应用工厂](../seethrough/web/app.py)、[任务管理器](../seethrough/web/jobs.py)、[路由](../seethrough/web/routes.py) | 每个 app 独立任务状态，创建应用不启动线程、不建运行目录、不加载 torch |
| 页面 | [首页模板](../seethrough/web/templates/index.html)、[查看器模板](../seethrough/web/templates/viewer.html) 及静态资源 | HTML/CSS/JS 独立维护，使用 Jinja 转义及 JSON 数据传递 |
| 日志与进度 | [events.py](../seethrough/events.py) 与任务日志 handler | 真实步数事件替代解析 tqdm；仅收集当前 worker 线程日志，不重定向全局 stdout |
| MCP 和开发工具 | [MCP](../seethrough/mcp.py)、[基准工具](../tools/benchmark_memory.py)、[Sage 工具](../tools/sage_ab.py) | 无导入即执行行为，基准无本机路径绑定，MCP 继续只依赖标准库 |

根入口保留兼容：

- [run_infer.py](../run_infer.py)：1286 行变为 17 行。
- [webui.py](../webui.py)：1235 行变为 45 行。
- [mcp_server.py](../mcp_server.py)：328 行变为 16 行。

这些行数变化来自职责迁移，不是删除推理功能。底层 `modules/` 和 `annotators/` 保留原命名空间，避免影响自定义 Diffusers 模型和 checkpoint。额外修复了 [LaMa 分支](../utils/torchcv.py) 对已删除调试函数的无效导入，并以 fake inpainter 验证真实分支可运行。

## 正确性与兼容性

**142 项 CPU 回归测试通过。** 原有激活分块、VAE、预算、取消、OOM 和损坏保护覆盖保留，并扩展了配置、引擎隔离、任务串行、接口和打包边界测试。测试直接导入生产代码，通过 fake backend / fake engine / fake model 注入依赖，不再使用 AST/exec 抽取生产函数。

- 原 CLI 参数、MCP 工具、HTTP 路由、状态字段及 PSD 命名保持兼容。
- 原生 `python -S` 独立进程验证配置、引擎、MCP 和工具的轻量导入；MCP initialize/list/ping 实际 stdio 协议验证通过。
- Flask test client 验证提交、错误恢复、状态、旧任务下载、查看器与真实小 PSD 重排；前端两份 JS 的 `node --check` 通过。
- 普通 OOM 可以清理后重新运行；CUDA 上下文损坏时，engine、WebUI 和基准工具统一拒绝继续。基准的 `--continue-on-error` 不能绕过这个限制。
- 共享 Python 环境没有安装或升级依赖，没有启动替代 Web 服务。

## 完整 GPU 对照

使用重构前优化版源码快照，与重构后代码分别在同一 RTX 5080 16GB 上串行测试。NF4，auto 注意力，种子 42，图层 30 步，深度 768 / 4 步，画布 2048，分配预算 14 GiB，`max_split_size_mb:128`。1536 使用已有星野爱图片，2048 使用已有约尔图片；同一配置的前后输入完全一致。

| 分辨率 | 重构前 allocated 峰值 | 重构后 allocated 峰值 | 重构前耗时 | 重构后耗时 |
|---|---:|---:|---:|---:|
| 1536 | 7.2312 GiB | 7.2309 GiB | 310.2 秒 | 335.4 秒 |
| 2048 | 10.8032 GiB | 10.8032 GiB | 590.8 秒 | 595.4 秒 |

峰值未增加，满足不超过基线 5% 的验收标准。1536 的总时长上升主要出现在清理、后处理及导出区间；身体／头部去噪分别为 135.31→135.64 秒、113.99→113.91 秒。2048 两个去噪区间也基本一致。本轮只有单次对照，不把总耗时波动解释为确定的结构性能收益。

**逐层比较结果：** 两种分辨率的 RGBA 和深度 PSD，图层像素全部逐值相同；名称、边界、顺序和 PSD JSON 元数据也完全相同。1536 为 14 个部件，2048 为 15 个部件。

原始证据保存在本地 `output_bench/`（重构前后 `benchmark.json`、逐层像素比较 JSON 与重构前源码快照），该目录已被 `.gitignore` 排除，不随仓库分发。

## 打包与使用

[pyproject.toml](../pyproject.toml) 提供应用、Web、MCP 和工具入口，dev/web/nf4 可选依赖组，pytest 配置及明确的页面资源规则。[环境约束](../constraints/windows-cu130.txt) 记录已测 Windows/CUDA 环境，不表示所有平台的通用锁文件。

离线 wheel 构建通过。独立解包后验证首页与四份 JS/CSS 返回正常；包中包含两个模板、四份静态资源，没有权重、输出和历史任务。创建并渲染应用没有导入 torch，也没有创建运行目录。

原使用方式不变，更新代码后重启项目 WebUI 即可载入新结构。Python 嵌入接口、测试和基准用法见 [架构说明](architecture.md)。

尚未进行新一轮浏览器视觉自动化或真实 12GB 显卡验证；本轮 Web 检查为工厂／路由／JS 测试，GPU 验收为上述两张图及本机配置。
