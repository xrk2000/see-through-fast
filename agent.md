# 自动化入口

See-through Fast 将单张插画转换为透明图层、部件深度与 PSD。安装和首次启动见 [README](README.md)，参数与环境见[配置参考](docs/configuration.md)，CLI、Python、HTTP、MCP 的请求与返回结构见[接口文档](docs/api.md)。

| 任务 | 入口 |
|---|---|
| 单次或目录批处理 | [CLI](docs/api.md#cli)：`python run_infer.py --srcp input.png --save_to_psd --json` |
| 程序内复用模型 | [Python 引擎](docs/api.md#python-引擎)：先配置分配器，用上下文管理器关闭引擎与事件生成器 |
| 排队、进度、预览和下载 | [HTTP](docs/api.md#http)：`python webui.py`，默认 `http://127.0.0.1:8765` |
| 工具调用 | [MCP stdio](docs/api.md#mcp-stdio)：客户端直接启动 Python 和 [MCP 入口](mcp_server.py) |

自动化调用遵循以下约定：

- 显式设置 `nf4`、`resolution`、`export_size` 可避免入口差异。CLI / Python 逐项补齐缺省值；HTTP 固定默认为 bf16 / 2048 / 2048；MCP 仅在三项**全部缺省**时查询推荐。
- CLI 导出 PSD 须加 `--save_to_psd`；`--json` 写批次汇总，stdout 仍有日志。MCP stdout 则只承载协议，不能混入启动提示。
- 使用 `status` 或 `/api/job/<id>` 轮询 `queued` / `running`，直到 `done` / `error`。当前 MCP `wait` 不能可靠等待排队任务；`/api/state` 返回含 `jobs` 数组的对象。
- 单个 Web 队列串行执行；跨进程没有设备调度锁，应由一个推理进程负责设备。任务运行中不要改写或删除其目录；终态后获取最终产物清单。
- `low_vram`、`frame_microbatch`、`vae_on_cpu` 的作用与冲突见[配置参考](docs/configuration.md#推理参数)。`frame_microbatch` 要求 `low_vram`；CPU VAE 要求 `decode_batch=1`、`attention=auto`。
- 模型目录优先级为显式参数 > `SEETHROUGH_MODEL_DIR` > 项目默认目录。项目不自动读取 `.env`；Web 模型设置来自服务进程环境。默认图片通过应用 settings 配置。
- 普通 OOM 后可重新提交；工作线程报告 CUDA 上下文损坏时重启 Web。根据结构化状态与错误字段处理故障，不解析日志中的阶段文字。

代码组织见[架构说明](docs/architecture.md)，显存选项细节见[低显存模式](docs/low_vram.md)，具体硬件数据仅见[基准记录](docs/benchmarks.md)。
