# 接口与集成

[返回 README](../README.md) · [配置参考](configuration.md)

CLI、Python 引擎与 Web 工作队列共用推理实现；MCP 是纯标准库 HTTP 客户端。参数缺省行为并不相同，集成前先看[入口默认值](configuration.md#入口与默认值)。

## CLI

从项目根运行，输入可以是图片或图片目录；同批图片复用引擎：

```sh
python run_infer.py --srcp input.png --output output --save_to_psd --json
python run_infer.py --srcp inputs --output output --save_to_psd --nf4 --resolution 1280 --export_size 2048
python run_infer.py --help
```

安装包后也可用 `seethrough`。`--output` 默认 `output`，相对路径按当前工作目录解释。目录输入只扫描当前层，跳过隐藏文件名，按 BMP / JPG / PNG / JPEG / WebP / JXL 扩展名筛选，不递归也不保证排序；实际解码支持取决于 Pillow 环境。CLI 不加 `--save_to_psd` 就不会导出 PSD。

`--json` 在整批成功完成后写 `results.json`，stdout 仍包含日志和 `[json] <路径>`，不是纯 JSON 流。字段如下：

| 层级 | 字段 |
|---|---|
| 顶层 | `config`、`model_dir_resolved`、`repo_layerdiff`、`repo_depth`、`images`、`total_seconds` |
| `config` | 最后一张图的生效 `InferenceConfig`，另加 `srcp`、`output` |
| `images[]` | `src`、`name`、`layers`、`parts`、`psd`、`depth_psd`、`seconds`、`peak_gb`、`memory` |

`layers` 为阶段一图层数，`parts` 为最终部件数；未开启 PSD 时两个 PSD 路径为 `null`。`peak_gb` 是整图 allocated 峰值除以 `2**30` 后保留两位小数，不是 reserved 峰值。输出路径不保证绝对路径。批次中途失败不会生成完整的新汇总；已有汇总不能作为当前批次成功的标志。

退出码：成功为 0；argparse 的缺失必填项、未知参数等为 2；配置校验、互斥的 `--nf4 --bf16` 及运行异常通常为 1。不要将所有非零退出都解释为推理故障。

## Python 引擎

先配置分配器，再导入可能加载 `torch` 的依赖。引擎使用上下文管理器；事件生成器也用 `closing`，确保提前 `break` 或异常时释放执行锁、清理回调并恢复注意力设置。

```python
from contextlib import closing
from seethrough.runtime.bootstrap import configure_allocator

configure_allocator()  # 必须在 import torch 或其他推理依赖之前

from seethrough.config import InferenceConfig
from seethrough.engine import InferenceEngine

config = InferenceConfig(
    nf4=None,
    resolution=None,
    export_size=None,
    save_to_psd=True,
    low_vram=True,
    frame_microbatch=False,
    vae_on_cpu=False,
    attention="auto",
    decode_batch=1,
)
with InferenceEngine() as engine:
    with closing(engine.run("input.png", "output", config)) as events:
        for event in events:
            if event.kind == "stage3":
                print(event.payload["psd"])
    print(engine.last_config.as_dict())
    print(engine.last_memory)
```

[InferenceEngine](../seethrough/engine.py)导入与构造不会加载模型或启动 CUDA；消费 `run()` 生成器才开始工作。同一引擎可顺序处理多张图。同进程引擎执行有锁，不提供跨进程 GPU 调度；应由一个进程负责设备推理。

| `InferenceEvent.kind` | `payload` |
|---|---|
| `stage1-start` / `stage2-start` / `stage3-start` | `None` |
| `stage1` | `layers`（tag → RGBA 数组）、`fullpage`；已缩放至导出画布 |
| `stage2` | `depths`（tag → 深度数组）、`depth_meta` |
| `stage3` | `psd`（路径或 `None`）、`parts`、`total`（秒）、`hair`、`zparts`、`memory` |

`zparts` 为远到近排列的 `{tag, img, dimg, median, xyxy}` 列表；`hair` 为头发拆分图或 `None`。这些事件含内存数组，不能直接当 JSON 发送。`on_progress` 收到 [ProgressEvent](../seethrough/events.py) 的 `stage`、`substage`、`current`、`total`；`progress_cb(pct, note)` 接收阶段三子步骤进度。兼容方法 `run_single_staged()` 返回 `(kind, payload)` 元组，新集成优先使用 `run()`。

## HTTP

```sh
python webui.py --host 127.0.0.1 --port 8765
```

Web 使用一个队列和工作线程串行执行任务，模型在任务运行时延迟加载。创建 [create_app](../seethrough/web/app.py) 本身不启动工作线程；嵌入服务须对 `app.extensions["seethrough_jobs"]` 调用 `start()`，退出时调用 `close()`。默认任务目录是项目根下的 `webui_runs`，可在创建应用时配置。

| 方法 | 路由 | 返回 / 用途 |
|---|---|---|
| GET | `/` | Web 页面 |
| GET | `/api/default-image` | 运营者配置的图片；未配置或文件无效为 404 |
| GET | `/examples/<name>` | 仓库 `examples/` 官方示例图；不存在或越界为 404 |
| GET | `/api/recommend` | `{vram_gb, nf4, resolution, export_size, resolution_depth}`；直接返回硬件探测结果，不做 NF4 兼容性修正 |
| GET | `/api/env` | 环境自检：`{python:{executable,version,venv}, cuda:{available,gpu,torch,error}, sr:{cugan,seedvr2}, model:{dir,origin,source,repos,nf4_ready,bf16_ready,recommended_nf4}}`；只检查不下载；`sr` 为超分权重可用性（轻量存在性检查，供按需导出控件禁用缺权重选项） |
| POST | `/api/submit` | multipart 上传，成功为 `{"id":"任务ID"}`，状态码 200 |
| POST | `/api/job/<jid>/export` | 拆图完成后按需超分/导出 PSD（原任务第四阶段）：JSON 或表单字段 `src`（图片 stem，缺省取第一张）、`export_size`（`0` = 同推理分辨率；其余为 64 的倍数、最大 8192）、`upscaler`（off/cugan/seedvr2）；导出任务入同一队列，返回 `{"id":"导出任务ID","parent":jid}`。该任务只是队列串行的内部载体，**WebUI 任务列表不显示**，进度/错误写入父任务日志并由父任务卡项目行展示；MCP 仍可用返回 id 经 `status`/`wait` 跟踪。真实重采样时另写超分部件集（`out/stage3_parts/<src>__<尺寸>[_<超分>]/`）并把摘要回填父任务 `sr` 字段；超分部件集可经查看器打开（`parts_only` 回退） |
| GET | `/api/state` | `{"jobs":[],"worker_broken":false,"worker_error":""}` |
| GET | `/api/job/<jid>` | 单个任务对象；不存在为 404 JSON 错误 |
| GET | `/runs/<jid>/<path:rel>` | 任务目录中的既有文件，通常使用 `out/...`；不存在为 404 |
| GET | `/viewer/<jid>/<srcname>` | 图层查看器；`srcname` 为不含扩展名的图片名。超分部件集（如 `sample__2048_seedvr2`）无阶段1图层时回退为部件模式（数据带 `parts_only: true`）；两者皆无为 404 |
| POST | `/viewer/<jid>/<srcname>/reorder` | 用已导出部件重排生成 PSD 与预览，不运行推理；`save` 为真时写回原项目 |
| GET | `/api/project/<jid>` | 下载任务项目文件 `.stpx`（zip 容器）；任务目录不存在为 404 |
| POST | `/api/import` | multipart 字段 `project` 上传 `.stpx` / `.zip`，恢复为已完成任务 |

`/api/state` 返回对象而非数组，`jobs` 按提交顺序排列，最新在末尾。任务状态只保存在当前服务进程内，重启后不会从产物目录恢复任务列表。

提交时，重复的 `files` 表单字段可上传多张图片，扩展名限 PNG / JPG / JPEG / WebP（不区分大小写）。服务去掉上传文件名中的目录部分后拒绝无效名和重复名。图片按保存后的文件名排序处理；输出使用文件名主干，同批应避免如 `a.png` 与 `a.jpg` 这样的主干重名。

下例显式提供三个关键参数，避免依赖固定默认值。Windows 可将 `curl` 改为 `curl.exe`：

```sh
curl -F "files=@input.png" -F "nf4=1" -F "resolution=1280" -F "low_vram=1" -F "frame_microbatch=0" -F "vae_on_cpu=0" http://127.0.0.1:8765/api/submit
```

完整字段、整数取整与裁剪、布尔字符串、冲突规则见[配置参考](configuration.md#http-与-mcp-参数转换)。错误通常为 `{"error":"说明"}`：提交参数、上传扩展名或保存失败为 400；工作线程损坏或队列关闭为 503，并带 `worker_broken`。普通 OOM 后可以继续提交；CUDA 上下文损坏时须重启服务。

### 任务与结果结构

| 字段 | 含义 |
|---|---|
| `id` / `status` | ID；状态为 `queued`、`running`、`done`、`error` |
| `cfg` / `files` | HTTP 归一化后的请求配置 / 上传文件名数组；`cfg` 不保证等于引擎最终生效配置 |
| `stage` / `progress` | 人类可读阶段文字 / 0–100 的进度；不要解析阶段文字判断终态 |
| `results` | 中间预览和最终结果的混合数组 |
| `sr` | 按需超分摘要（仅完成过重采样导出的任务）：`{<图片 stem>: {src,size,upscaler,label,parts,psd,viewer,preview?,depth?,seconds,t}}`；`psd` 为主页「下载 PSD」的数据源，`preview` 为前后对比条的数据源（新标签页直接打开图片），`viewer` 为超分部件查看器（对比条不再链接，供手动/MCP 使用），URL 按父任务 ID 前缀 |
| `log_tail` | `/api/state` 最多 40 行，单任务接口最多 60 行 |
| `dir` | 服务端任务目录 |
| `t0` / `t1` | 开始 / 结束时间，Unix 秒；尚未发生时为 `null` |
| `error` / `memory` | 错误文字 / 最近处理图片的显存报告，初始为空字符串 / `null` |

轮询 `queued` 和 `running`，直到 `done` 或 `error`。`results` 会随阶段完成而更新，并非一张输入对应一项；预览可在任务运行中查看。最终结果项通常具有以下字段，可选项可能缺失或为 `null`：

| 字段 | 含义 |
|---|---|
| `name` | 图片主干名或带阶段描述的显示名 |
| `psd` / `depth` / `json` | 主 PSD / 深度 PSD / 部件元数据的相对 URL |
| `preview` / `sheet` | 合成预览 / 缩略图拼板的相对 URL |
| `viewer` / `vlabel` | 查看器 URL / 显示文字，URL 可带 `#parts` 或 `#depth` |
| `layers` | 最终预览读取到的 PSD 图层数，预览生成成功时提供 |

结果中的 `json` 是部件元数据，不是 CLI 批次汇总或显存报告。任务完成后读取最终下载清单；运行期间不要删改任务目录。

### 重排 PSD

请求为 JSON，例如三个部件的完整排列：

```json
{"order": [2, 0, 1]}
```

索引对应 `stage3_parts/<srcname>/manifest.json` 的条目，顺序为远到近（PSD 底到顶）。必须是从 0 开始、无重复无遗漏的全部整数索引。成功返回：

```json
{
  "psd": "/runs/JOB_ID/out/stage3_sample_adjusted.psd",
  "preview": "/runs/JOB_ID/out/stage3_sample_adjusted.png",
  "order": ["part_c", "part_a", "part_b"]
}
```

返回 `order` 是 tag 数组。重排需要现有部件清单和主 PSD，缺失为 404，排列无效为 400；重复操作覆盖同名 adjusted 文件，不替换原主 PSD。

查看器还会发送 `order_files`，即按远到近排列的完整部件文件名数组。文件名在保存后仍然稳定。服务端优先按这些文件名定位部件，以支持同一页面连续保存和导出。只传 `order` 的客户端应在保存后重新读取清单索引。`save` 只接受 JSON 布尔值。

请求体可加 `"save": true` 把当前 z 序**保存回原项目**（不生成 adjusted 文件）：按远到近顺序重写主 PSD `<src>.psd`（保持裁剪层 + xyxy 偏移的原表示）、深度 PSD `<src>_depth.psd`（仅当全部部件都有深度文件，否则保留原文件）、`<src>.psd.json` 的 `parts` 键序、`stage3_parts/<srcname>/manifest.json`（条目按新顺序重排并把 `i` 重新编号为 0..n-1，文件名不变）以及 `stage3_<srcname>_zorder.txt`。保存后再次打开查看器默认即为新 z 序。成功返回：

```json
{"saved": true, "depth_psd": true, "order": ["part_b", "part_a"], "psd": "/runs/JOB_ID/out/sample.psd"}
```

`depth_psd` 表示深度 PSD 是否已同步重写。

查看器页面与接口的对应关系：部件模式（`#parts`）左栏自上而下按图层由近到远排列（顶行 = 最近），全显/全隐位于左栏顶部；行支持拖拽或 ↑↓ 调整 z 序，“导出调整后 PSD”按钮把当前左栏顺序转换为上文的远到近 `order` 提交，“保存”按钮以 `save: true` 提交同一顺序写回原项目，接口契约不变。叠加模式（默认）下点击画布选中最上层命中的部件并高亮对应行，主画布在合成图上叠加该部件的 xyxy 位置框与 mask 剪影（取自拆分图 alpha 通道）；左栏行名与“单独看”同样可选，再次点击同一部件（画布或行名）取消选中，点空白同样取消。对照模式（含 `#depth` 入口）通过左栏行名或“单独看”选择部件：左画布单独显示该部件、右画布显示其深度图（拉伸/伪彩仅为显示，落盘灰度为原始值），画布点击不改变选择，主画布与深度画布均不叠加位置框。阶段1 图层模式（默认）保持插入序，行不可拖拽。主界面任务卡右上角的折叠按钮只隐藏该卡进度与日志，状态保存在浏览器 localStorage。

### 项目文件（.stpx）

任务完成时在任务目录写出 `project.json`：`{"format":"see-through-project","version":1,"id":…,"created":…,"files":[…],"cfg":{…},"t0":…,"t1":…,"memory":…}`。`GET /api/project/<jid>` 把任务目录打包为 zip 容器（根 `project.json` + `in/` + `out/`）下载为 `see-through-<jid>.stpx`；PNG / PSD 成员不压缩，其余 deflate。缺失 `project.json` 的旧目录会按磁盘内容合成最小元数据。

`POST /api/import` 接受 `.stpx` / `.zip`。项目包须包含有效的根 `project.json`。`in/` 接受 PNG、JPEG、WebP，`out/` 还可包含 PSD、JSON 和 TXT。上传与解压总量分别限 4 GiB，单个成员限 1 GiB，项目元数据限 256 KiB，其他 JSON 限 2 MiB，每包最多 4096 个成员。非法路径、重复成员和超出限制的包会被拒绝。

导入成功返回 `{"id":"新任务ID","files":[…]}`。任务状态为 `done`，原 ID 记入 `project.json.original_id`。任务卡从包内现有文件恢复 PSD、查看器和预览链接。缺少预览的项目仍可下载 PSD。导入任务支持再次导出、打开查看器和保存 z 序。

## MCP stdio

[mcp_server.py](../mcp_server.py)只需 Python 标准库，可使用推理环境之外的解释器。下例是合法 JSON；将两个绝对路径占位示例替换为实际路径。Web 服务应先在具备推理依赖的环境中启动：

```json
{
  "mcpServers": {
    "see-through": {
      "command": "C:/absolute/path/to/python.exe",
      "args": ["C:/absolute/path/to/see-through-fast/mcp_server.py"],
      "env": {
        "SEETHROUGH_WEBUI": "http://127.0.0.1:8765",
        "SEETHROUGH_MCP_AUTOSTART": "0"
      }
    }
  }
}
```

MCP 的 stdout 是按行 JSON-RPC 协议流，启动时不会输出普通日志；人类日志写 stderr。客户端直接启动解释器与脚本，不在外层添加向 stdout 打印提示的启动命令。

自动启动默认开启：首次工具调用检查 `/api/state`，不可达时用 **MCP 自身解释器**启动项目 Web 入口，日志写入 `webui_runs/mcp_webui.log`，等待就绪最多 90 秒。纯标准库解释器通常没有 Web / 推理依赖，因此上述配置关闭自动启动。自动启动仅适合本机常规地址；自定义远端服务应自行启动并关闭自动启动。它只从目标地址提取端口，不把目标主机传给子进程。

| 工具 | 输入 | 返回 |
|---|---|---|
| `recommend` | `{}` | 与 `/api/recommend` 相同 |
| `submit` | `images`：MCP 进程可读取的本地路径数组；可选字段见配置参考 | `{job_id, note}` |
| `status` | `job_id` | `{id, status, progress, stage, files, error, memory, results}` |
| `wait` | `job_id`；`timeout_s=900`，`poll_s=3`（最小 1 秒） | 正常返回 status 字段并增加 `seconds`；超时返回 `{job_id,status:"timeout",progress,stage,note}` |
| `jobs` | `limit=10`，建议正整数 | `{jobs:[摘要]}`，每个摘要的结果仅含 `name` |
| `export` | `job_id`；`src` 缺省取第一张图；`export_size=2048`（64 的倍数，最大 8192）；`upscaler=off`/`cugan`/`seedvr2` | `{export_job_id, job_id, src, note}`；用 `wait`/`status` 跟踪导出任务，产物写回原任务 `out/` |
| `artifacts` | `job_id` | 完成时 `{job_id,artifacts:[...]}`；否则返回状态和说明 |

**`submit` 仅在 `nf4`、`resolution`、`resolution_depth` 全部未指定时查询推荐。** 显式指定任意一项都会关闭此次自动补齐，其余项采用 HTTP 默认值。导出画布与超分不在 `submit` 参数中，拆图完成后用 `export` 工具按需导出（见[配置参考 · 按需导出](configuration.md#按需导出拆图后选择画布与超分)）。

当前 `wait` 仅对 `running` 持续轮询；遇到 `queued` 会提前退出，随后因空时间戳报工具错误。可靠的调用方应使用 `status` 轮询 `queued` / `running` 直到终态。`timeout_s=0`、`poll_s=0` 会恢复默认值。

`artifacts` 的每项含 `name`，以及存在的 `psd`、`depth`、`json`、`preview`、`sheet`，这些字段值为 `{url,path}`；`viewer` 是完整 URL。本地路径固定按 MCP 项目根的 `webui_runs/<job_id>/out` 推导：仅在与 Web 共享该默认目录时有效。远程服务或自定义 `runs_dir` 应使用 URL。

工具成功返回的业务 JSON 位于 MCP `result.content[0].text` 字符串内，调用方须再次解析；工具异常返回 `isError=true` 与错误文字。支持 `initialize`、`ping`、`tools/list`、`tools/call`，未提供 resources / prompts。

## 产物与显存报告

| 产物 | 内容 |
|---|---|
| `<name>.psd` / `<name>_depth.psd` | 彩色部件 / 部件深度，图层顺序 = 项目当前 z 序（默认按深度中位数远→近；查看器「保存」后为用户调整的顺序，超分/再导出沿用） |
| `<name>.psd.json` | `{parts, frame_size}`；`parts` 按 tag 索引，`frame_size` 为 `[高,宽]` |
| `<name>_memory.json` | 每图显存诊断；异常时也会尽力写入 |
| `results.json` | 仅 CLI `--json` 的批次汇总 |
| `stage1_layers` / `stage2_depths` / `stage3_parts` | Web 的分层 PNG 与清单；第三阶段清单条目含 `i,tag,file,dfile,median,xyxy` |
| `stage3_<name>_zorder.txt` | Web 的最终部件顺序文字清单 |

[显存报告](../seethrough/runtime/memory.py)顶层字段为 `peak_allocated_bytes`、`peak_reserved_bytes`、`stages`、`configuration`、`allocator_environment`。每阶段含 `stage`、`seconds`，CUDA 可用时另含 allocated / reserved 当前值与峰值、驱动空闲 / 总量、分配器名称；原生分配器还提供 `inactive_split_bytes` 等计数。异常阶段可有 `error`。

`configuration.budget` 为预算记录或 `null`；有记录时包含 `requested_gb`、`limit_gb`、`total_gb`、`fraction`、`device`、`source`。整图峰值跨阶段保留；Web `memory` 仅代表最近处理的图片，不是整批聚合。`reserved - allocated` 不等于直接测得的碎片量。具体硬件数据因设备而异，不作统一承诺。
