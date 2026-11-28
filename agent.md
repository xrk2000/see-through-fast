# agent.md — See-through Fast Agent 使用指南

给 AI agent / 自动化脚本读的操作手册。一句话:**单张动漫插画 → 多层透明 PSD(+ 逐层深度 PSD),LayerDiff 3D + Marigold 3D + LaMa 三阶段纯推理**。

## 目录地图
| 路径 | 说明 |
|---|---|
| `run_infer.py` | CLI 推理入口(全部参数见 `--help`) |
| `webui.py` | 本地 Web 服务(队列 / 进度 / 预览 / 下载) |
| `mcp_server.py` | stdio MCP 服务器(纯标准库,转发 WebUI HTTP API) |
| `start.bat` | 人类一键启动(webui / cli / mcp 三模式) |
| `models/SeeThrough/` | 模型仓库目录(联接或自动下载) |
| `webui_runs/<任务id>/out/` | WebUI 任务产物 |
| `output*/` | CLI 产物目录 |

## 开发接口

根入口保留兼容启动，业务代码位于应用包。嵌入调用使用 [InferenceEngine](seethrough/engine.py) 和 [InferenceConfig](seethrough/config.py)，通过上下文管理器关闭引擎，并显式关闭未消费完的事件生成器；不要直接修改旧入口的私有缓存变量。Web 集成使用 [create_app](seethrough/web/app.py) 与可注入的 [JobManager](seethrough/web/jobs.py)。

导入配置、MCP 或构造引擎不会加载 CUDA；独立 Python 调用应先执行分配器 bootstrap，再导入／使用推理依赖。详细规则见 [架构说明](docs/architecture.md) 与 [结构验收](docs/structure_validation.md)。测试通过 `python -m pytest tests -q` 运行，基准工具通过 `python tools/benchmark_memory.py --help` 查看参数。

## 环境与配置
- Python 3.10-3.12,依赖 `pip install -r requirements.txt`(modelscope 源可选装 `modelscope`)
- **模型解析链**(全入口一致):`--model_dir` 参数 > 环境变量 `SEETHROUGH_MODEL_DIR` > 项目内 `models/SeeThrough`;缺失仓库自动下载
- **模型下载源**:`--model_source` / 环境变量 `SEETHROUGH_MODEL_SOURCE` = `auto`(HF 失败换 ModelScope,默认)| `hf`(`HF_ENDPOINT=https://hf-mirror.com` 可镜像)| `modelscope`
- 环境变量总表:`SEETHROUGH_MODEL_DIR`、`SEETHROUGH_MODEL_SOURCE`、`HF_ENDPOINT`、`SEETHROUGH_WEBUI`(MCP 用)、`SEETHROUGH_MCP_AUTOSTART`(默认 1)、`SEETHROUGH_PYTHON`(start.bat 用)

## 入口 1:WebUI HTTP API(最通用)
启动:`python webui.py --port 8765`(首次含模型加载;单进程内任务自动排队)

| 端点 | 方法 | 说明 |
|---|---|---|
| `/api/recommend` | GET | 按显存推荐 `{vram_gb, nf4, resolution, export_size}` |
| `/api/submit` | POST multipart | 字段 `files`(可多个)+ `resolution/export_size/resolution_depth/steps/seed/attention/activation_chunk_size/vram_limit_gb` + `nf4/low_vram/frame_microbatch/vae_on_cpu/tblr_split/no_stage_offload/vram_trace`(`1/0`)→ `{id}` |
| `/api/state` | GET | 全部任务(数组,最新在末尾) |
| `/api/job/<id>` | GET | 单任务:`status`(queued/running/done/error)、`progress`、`stage`、`results[]`、`log_tail[]` |
| `/runs/<id>/out/<文件>` | GET | 任务产物静态服务(PSD/PNG/JSON) |
| `/viewer/<id>/<图名>[#parts\|#depth]` | GET | 交互查看器页 |

进度解析:`results[]` 每阶段即时追加;`stage` 文本含 "阶段 N/3" 与子步骤。
注意:直连 HTTP API 时 `nf4` 缺省为 `0`(bf16,小显存卡会 OOM);MCP `submit` 未指定时会自动按推荐补齐。

显存参数：`activation_chunk_size` 默认 1024，0 关闭；`vram_limit_gb` 留空自动（Windows 为总显存90%），0 取消限额，正数使用 GiB。任务 `memory` 与每图 `<图名>_memory.json` 包含整图 allocated/reserved 峰值、分阶段数据和预算；`reserved - allocated` 不是碎片的直接测量。普通 OOM 清理后允许继续提交，CUDA 上下文损坏时服务会拒绝后续推理并要求重启。

## 入口 2:CLI(批处理 / 单次调用)

可选 `--low_vram` 仅卸载 LayerDiff 跳连；`--frame_microbatch` 须同时启用前者，进一步节省工作空间但可能产生数值差异；`--vae_on_cpu` 使用 CPU float32 编解码，要求 `decode_batch=1`、`attention=auto`。这些选项与 compile/group_offload/no_stage_offload 冲突，不会改变 Marigold 策略、自动开启 NF4 或降低分辨率。详见 [低显存模式](docs/low_vram.md)。
```bat
python run_infer.py --srcp <图或目录> --save_to_psd --nf4 --resolution 1280 --export_size 2048 --json
```
- `--json`:整批完成后写 `<output>/results.json` 并打印 `[json] <路径>`;结构:
  `{config, model_dir_resolved, repo_layerdiff, repo_depth, images: [{src,name,layers,parts,psd,depth_psd,seconds,peak_gb}], total_seconds}`
- 退出码:`0` 成功 / `2` 参数错误 / `1` 运行错误(含模型缺失下载失败)
- 不带 `--resolution/--nf4/--export_size` 时按显存自动(启动日志 `[auto]` 行打印所选)

## 入口 3:MCP(stdio)
```json
{"mcpServers": {"see-through": {"command": "<python 绝对路径>", "args": ["<项目根>/mcp_server.py"]}}}
```
- 工具:`recommend` / `submit`(images=本地路径数组)/ `status` / `wait`(轮询到完成)/ `jobs` / `artifacts`(本地绝对路径 + URL)
- WebUI 不可达时自动拉起(日志 `webui_runs/mcp_webui.log`;`SEETHROUGH_MCP_AUTOSTART=0` 关闭)
- 注意:**stdout 是纯协议流**——MCP 客户端请直接 `python mcp_server.py`,不要套 start.bat 之外还有输出的命令;人类调试日志在 stderr

## 硬性约束
1. **单 GPU 串行**:任何时刻只允许一个 CUDA 推理进程;WebUI 内部已排队,别再并发起第二个 webui/CLI
2. 任务运行中不要删改 `webui_runs/<id>/`;产物任务完成(`status=done`)后才可取用
3. `models/` 对代码只读;下载产物会写入该目录
4. 推理产物 PSD 图层名 = 语义 tag(如 `front hair`、`face`、`irides-l`);z 序 = 深度中位数排序(远→近 = PSD 底→顶)
5. 显存不足报 CUDA OOM 时:降 `--resolution`(768/1024)或加 `--nf4`;`recommend` 可预查

## 常见配方
| 目标 | 做法 |
|---|---|
| 一张图分层 PSD | CLI 最简:`run_infer.py --srcp x.png --save_to_psd`(全自动按显存) |
| 批量目录 | `--srcp <目录>`(同进程复用模型,第二批起免加载) |
| 低显存机器 | `--nf4 --resolution 768 --export_size 1024`(8GB 可跑) |
| 拿部件 z 序 | 读 `webui_runs/<id>/out/stage3_<图名>_zorder.txt` 或 `stage3_parts/<图名>/manifest.json` |
| 手动调序重导 | POST `/viewer/<id>/<图名>/reorder` body `{"order":[部件索引完整排列]}`(远→近)→ 返回 `stage3_<图名>_adjusted.psd` |
| 只看推荐配置 | GET `/api/recommend` 或 MCP `recommend` |
