# 变更日志

记录用户可见的功能、修复与文档变化。尚未归入发布标签的条目列在 Unreleased 中，发布时再关联版本与日期。

## Unreleased / 未发布

### 新增与改进

- 增加可选低显存设置：`low_vram` 将 LayerDiff 跳连暂存 CPU，`frame_microbatch` 在此基础上按帧执行独立空间运算，`vae_on_cpu` 使用 CPU float32 完成 LayerDiff VAE 编解码。选项默认关闭，跨帧混合和训练路径保持原有行为；微批次可能产生数值差异。使用限制见 [低显存模式](docs/low_vram.md)。
- WebUI 支持由应用配置指定默认图片，并提供上传图片预览与选择状态反馈。
- 扩大 V3 头部二次推理的裁剪范围，使头饰等邻近区域能够进入头部分层流程。
- WebUI 增加 `--open-browser` 选项；Windows 启动脚本默认自动打开页面，未找到 Python 时显示配置提示。

### 修复

- 修复命令行帮助文本的百分号转义，使 `run_infer.py --help` 正常显示。

- 修正矩形 PSD 导出时的画布宽高处理。
- NF4 能力探测使用与量化块大小匹配的输入，减少因探测形状触发的额外回退或警告。

### 文档

- 整理公开项目文档，将安装使用、[开发架构](docs/architecture.md)、[低显存选项](docs/low_vram.md) 与 [基准说明](docs/benchmarks.md) 分开维护。
- 将 [原结构验收页](docs/structure_validation.md) 保留为旧链接入口，集中指向持续维护的指南与本日志。
