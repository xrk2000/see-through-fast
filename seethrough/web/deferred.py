"""拆图后按需导出:从任务落盘的 stage3 部件按任意画布/超分重建 PSD。

与提交时的一次性导出解耦:推理产物(推理分辨率部件 PNG + manifest +
frame.json)在任务完成时已落盘;本模块读取它们,按目标画布与超分算法
重建 PSD,供 WebUI / MCP 的导出动作调用。旧任务无 frame.json,不提供
按需导出(其 PSD 在提交时已按当时参数产出)。
"""
import time
from pathlib import Path

from .reorder import load_parts, read_json

MAX_EXPORT_SIZE = 8192
UPSCALERS = ('off', 'cugan', 'seedvr2')


def export_output_names(srcname, target, upscaler, same):
    """按需导出的产物文件名(相对 out 目录):默认导出沿用 <src>.psd,
    其余带画布/超分后缀,与一次性导出产物互不覆盖。"""
    if same:
        base = srcname
    else:
        base = f"{srcname}_{target}" + ('' if upscaler == 'off' else f"_{upscaler}")
    return {'psd': f'{base}.psd', 'depth': f'{base}_depth.psd', 'json': f'{base}.psd.json'}


# SeedVR2 上限:8192 导出实测子进程 CUDA/整机内存崩溃(分块含重叠超预算 +
# 碎片累积;分块预算已修,但 8192 不再开放,超大画布用 cugan 或 off)。
SEEDVR2_MAX_SIZE = 4096


def normalize_export_request(target, upscaler):
    """校验并规整导出请求;target 为 64 倍数的正整数且不超过 8192,
    0 是「同推理分辨率」哨兵(export_from_manifest 内解析为 frame 边长)。
    SeedVR2 不接受超过 4096 的画布(8192 实测崩溃)。"""
    try:
        target = int(target)
    except (TypeError, ValueError) as error:
        raise ValueError('导出画布必须为整数') from error
    upscaler = (upscaler or 'off')
    if upscaler not in UPSCALERS:
        raise ValueError(f'未知的超分模型({"/".join(UPSCALERS)})')
    if target == 0:
        return 0, upscaler
    if target <= 0 or target > MAX_EXPORT_SIZE:
        raise ValueError(f'导出画布需在 64..{MAX_EXPORT_SIZE} 之间')
    if target % 64:
        raise ValueError('导出画布需为 64 的倍数')
    if upscaler == 'seedvr2' and target > SEEDVR2_MAX_SIZE:
        raise ValueError(
            f'SeedVR2 超分画布上限 {SEEDVR2_MAX_SIZE}(8192 实测子进程显存/整机内存崩溃),'
            f'超大画布请用 cugan 或 off')
    return target, upscaler


def export_from_manifest(job_dir, srcname, target, upscaler='off', model_dir=None,
                         progress_cb=None, log_cb=None):
    """从 stage3 部件清单按需导出 PSD。

    job_dir 为任务根目录(其下 out/stage3_parts/<srcname> 含 manifest.json
    与部件 PNG);target 为导出画布边长;upscaler 为 off/cugan/seedvr2
    (目标不大于推理画布时自动跳过模型超分,直接缩放)。progress_cb(text)
    接收阶段与「部件 i/n」粒度的进度文字;log_cb(line) 接收 SeedVR2 子进程
    日志行(写入任务日志)。

    返回 dict:psd/depth/json 为绝对路径,size/upscaler/label/seconds 为
    导出元信息;真实重采样时另写部件集并给出 parts_name(stage3_parts 下
    的目录名,部件查看器可直接打开);目标与推理画布一致且无超分时若 PSD
    已存在则直接返回(noop=True),不重复写盘。
    """
    from ..sr_common import load_export_upscaler, release_export_upscaler, upscale_parts

    target, upscaler = normalize_export_request(target, upscaler)
    note = progress_cb or (lambda text: None)
    out_dir = Path(job_dir) / 'out'
    parts_dir = out_dir / 'stage3_parts' / srcname
    manifest_path = parts_dir / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError('未找到部件清单:该任务可能未完成拆图')
    manifest = read_json(manifest_path)
    frame_path = parts_dir / 'frame.json'
    if not frame_path.is_file():
        raise FileNotFoundError(
            '旧任务缺少推理画布记录(frame.json),无法按需导出;请重新运行拆图')
    frame = read_json(frame_path)
    fh, fw = int(frame[0]), int(frame[1])
    if fh <= 0 or fw <= 0:
        raise ValueError('推理画布尺寸无效')
    if target == 0:
        target = fh  # 「同推理分辨率」哨兵

    same = upscaler == 'off' and (target, target) == (fh, fw)
    names = export_output_names(srcname, target, upscaler, same)
    psd_path = out_dir / names['psd']
    if same and psd_path.is_file():
        # 默认导出(推理画布、无超分)在任务完成时已产出,直接复用。
        return {**{k: str(out_dir / v) for k, v in names.items()},
                'size': target, 'upscaler': upscaler, 'label': 'Lanczos4',
                'seconds': 0.0, 'noop': True, 'parts_name': None}

    note('读取部件')
    parts = load_parts(manifest, fw, fh, False, lambda name: parts_dir / name)
    tag2pinfo = {}
    for item, part in zip(manifest, parts):
        tag2pinfo[part['tag']] = {'tag': part['tag'], 'img': part['img'],
                                  'depth': part['depth'], 'xyxy': part['xyxy'],
                                  'depth_median': item.get('median', 0.0)}

    t0 = time.time()
    sr_fn = model = None
    label = 'Lanczos4'
    try:
        if (target, target) != (fh, fw):
            if upscaler != 'off' and target > fh:
                note(f'装载超分模型({upscaler})')
                sr_fn, model, label = load_export_upscaler(upscaler, model_dir,
                                                           log_cb=log_cb)
            elif upscaler != 'off':
                note(f'目标 {target} 不大于推理 {fh},跳过模型超分直接缩放')
            # 层内并集(c′)与「部件 i/n」进度上报都在 upscale_parts 内部
            note(f'放大部件至 {target}({label})')
            export_parts = upscale_parts(tag2pinfo, (fh, fw), target, sr_fn,
                                          progress_cb=note)
            frame_out = (target, target)
        else:
            export_parts, frame_out = tag2pinfo, (fh, fw)
        note('写出 PSD')
        from ..exporting.psd import dump_psd_outputs
        # dump_psd_outputs 写盘后会弹出 img/depth 数组(瘦身 JSON):先取部件集
        parts_name = None
        zparts = None
        if (target, target) != (fh, fw):
            # 重采样部件集另存 stage3_parts/<src>__<target>[_<upscaler>]:
            # 部件查看器可直接打开超分结果(含 frame.json,支持链式再导出)
            parts_name = f'{srcname}__{target}' + (f'_{upscaler}' if upscaler != 'off' else '')
            zparts = [{'img': q['img'], 'dimg': q.get('depth'), 'tag': q['tag'],
                       'median': q.get('depth_median', 0.0), 'xyxy': q['xyxy']}
                      for q in export_parts.values()]
        dump_psd_outputs(export_parts, frame_out, str(psd_path))
        if parts_name:
            note(f'写出部件集({parts_name})')
            from .artifacts import stage_preview_parts
            stage_preview_parts({'dir': str(job_dir)}, zparts, parts_name,
                                frame=(target, target))
    finally:
        release_export_upscaler(model, upscaler)
    return {**{k: str(out_dir / v) for k, v in names.items()},
            'size': target, 'upscaler': upscaler, 'label': label,
            'seconds': time.time() - t0, 'noop': False, 'parts_name': parts_name}
