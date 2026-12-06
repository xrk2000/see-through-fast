'''超分共用的 alpha 感知逐层放大骨架(Real-CUGAN 与 SeedVR2 共享)。

契约:layers/fullpage 为源分辨率 uint8 RGBA;target 为导出画布边长(正方形);
sr_fn(ext_rgb01, (th, tw)) -> float32 [0,1] 数组(任意尺寸,调用方负责缩到精确
(th, tw));透明区 RGB 先经 alpha-bleed 延展仅为边缘引导,输出 alpha 仍用原值。
'''
import os

import cv2
import numpy as np

from utils.cv import smart_resize

# 层内并集超分(c′):同层部件(左右拆分出的 -r/-l 后缀)拼进并集画布一次推理,
# 相邻部件共享上下文/bleed。真实任务 A/B(26 部件、2048):耗时持平、几何不变,
# 接缝侧像素确有变化,但观感未获用户认可——默认仍逐部件(旧行为)。
# SEETHROUGH_SR_GROUP=1 启用并集;并集面积超过各部件面积之和的该倍数时
# 视为"分散"(如左右袖),该组仍逐部件,不为此付浪费。
GROUP_ENV = 'SEETHROUGH_SR_GROUP'
_GROUP_WASTE = 1.5


def grouping_enabled():
    return os.environ.get(GROUP_ENV, '0') == '1'


def _group_key(tag):
    '''层分组键:剥掉左右拆分后缀(-r/-l)。hairf/hairb 为不同深度层,天然不合并。'''
    return tag[:-2] if tag.endswith(('-r', '-l')) else tag


def load_export_upscaler(upscaler, model_dir=None, log_cb=None):
    '''导出阶段按需装载超分模型:返回 (sr_fn, model, label)。

    一次性管线(backend)与拆图后按需导出(deferred)共用;upscaler 为
    off/None/'' 时不装模型,返回 (None, None, 'Lanczos4')。log_cb(line)
    接收 SeedVR2 子进程的日志行(WebUI 写任务日志;缺省回显 stderr)。
    '''
    if upscaler in (None, '', 'off'):
        return None, None, 'Lanczos4'
    if upscaler == 'cugan':
        from .sr_cugan import load_cugan, tiled_upscale
        from .sr_weights import cugan_target, valid_cugan_file
        weight = cugan_target(model_dir)
        if not valid_cugan_file(weight):
            raise FileNotFoundError(
                f'Real-CUGAN 超分权重缺失或 SHA-256 校验失败: {weight}\n'
                f'请先运行 download_models.bat 选择选项 5,或 python tools/download_models.py --set sr')
        model = load_cugan(weight)
        return (lambda ext, size: tiled_upscale(model, ext)), model, 'Real-CUGAN 保守 4x'
    if upscaler == 'seedvr2':
        from . import sr_subproc
        if sr_subproc.subprocess_enabled():
            # 子进程隔离:SeedVR2 加载会留下 ~13-15 GB 进程内无法回收的 CUDA/驱动级
            # 主机内存(每轮再净涨 ~5.5 GB),子进程退出才由 OS 一次性归还;子进程崩溃
            # 也不拖垮 WebUI。详见 sr_subproc 模块 docstring。
            return sr_subproc.spawn_worker(model_dir, log_cb=log_cb)
        from .sr_seedvr2 import load_seedvr2, seedvr2_bbox
        model = load_seedvr2(model_dir)
        return (lambda ext, size: seedvr2_bbox(model, ext, size)), model, 'SeedVR2-3B'
    raise ValueError(f'未知的超分模型: {upscaler}(off/cugan/seedvr2)')


def release_export_upscaler(model, upscaler):
    '''导出用毕释放超分模型;model 为 None 时是空操作。

    SeedVR2 子进程模式:model 为 worker 句柄(dict),close_worker 终止子进程,
    其全部主机内存(含 ~13-15 GB CUDA/驱动级)由 OS 一次性回收。进程内回退
    模式:需先清 rope 轴向频率表的 lru_cache(缓存键含 self,会强引用 dit 实例,
    只 del model 无法回收),再 del + 清空显存缓存。
    '''
    if model is None:
        return
    if upscaler == 'seedvr2':
        if isinstance(model, dict):
            # 子进程 worker 句柄(按类型识别,不依赖开关 env,避免载入/释放间切换)
            from . import sr_subproc
            sr_subproc.close_worker(model)
            return
        # 进程内回退:清 rope 缓存 + del + 清空显存
        from .vendor.seedvr2.src.optimization.memory_manager import clear_rope_lru_caches
        dit = getattr(model, 'dit', model)
        if hasattr(dit, 'dit_model'):
            dit = dit.dit_model
        clear_rope_lru_caches(dit)
    del model
    import torch
    torch.cuda.empty_cache()


def side_weights(n, ov, lo_clamped, hi_clamped):
    '''一维线性混合权重(分块重叠防接缝用);贴边侧不渐隐。'''
    w = np.ones(n, np.float32)
    if not lo_clamped:
        w[:ov] = np.linspace(1.0 / ov, 1, ov)
    if not hi_clamped:
        w[-ov:] = np.linspace(1, 1.0 / ov, ov)
    return w


def extend_rgb_under_alpha(rgb01, a01, sigma=8.0):
    '''透明区 RGB 用归一化高斯模糊(alpha bleed)延展,给 SR 提供边缘颜色引导。'''
    if a01.min() > 0.03:
        return rgb01
    af = a01[..., None]
    num = cv2.GaussianBlur(rgb01 * af, (0, 0), sigma)
    den = cv2.GaussianBlur(a01, (0, 0), sigma)[..., None]
    ext = num / np.maximum(den, 1e-6)
    return np.where(af > 0.03, rgb01, ext)


def upscale_parts(tag2pinfo, frame_src, target, sr_fn=None, progress_cb=None):
    '''部件级导出放大:超分只服务 PSD 导出(推理分辨率部件 -> 导出画布)。

    每个 part 的 RGB 走 sr_fn(无则预乘 alpha 的 Lanczos4/AREA),alpha 单独
    LANCZOS4/AREA,depth 与 xyxy 坐标同步缩放;返回新 dict,不修改入参
    (zparts 预览仍持有推理分辨率数组)。frame_src 为推理画布 (src_h, src_w),
    target 为导出画布边长。

    层内并集(c′):同一层左右拆分出的部件(-r/-l)拼进并集画布一次推理再裁回,
    相邻部件共享同一批超分上下文与 alpha-bleed(接缝两侧连续);并集面积超过
    各部件面积之和 _GROUP_WASTE 倍时视为分散,该组回退逐部件。progress_cb(text)
    在每次模型调用前收到「部件 i/n」(组一次推进 k 件并标注层名)。
    '''
    src_h, src_w = frame_src
    sx, sy = target / float(src_w), target / float(src_h)
    note = progress_cb or (lambda text: None)

    def resize_rgba_premult(img, size):
        a = img[..., 3:].astype(np.float32) / 255.0
        prem = np.concatenate([img[..., :3].astype(np.float32) * a, a], axis=2)
        prem = smart_resize(prem, size, upscale_interpolation=cv2.INTER_LANCZOS4,
                            downscale_interpolation=cv2.INTER_AREA)
        a2 = prem[..., 3:]
        rgb = prem[..., :3] / np.clip(a2, 1e-6, None)
        # Lanczos 振铃会让预乘 alpha 越过 [0,1],不 clip 直接转 uint8 会回绕
        return np.concatenate([rgb.clip(0, 255), (a2 * 255.0).clip(0, 255)], axis=2).astype(np.uint8)

    def target_box(pd):
        x1, y1, x2, y2 = pd['xyxy']
        dx1, dy1 = int(round(x1 * sx)), int(round(y1 * sy))
        dx2, dy2 = min(target, max(dx1 + 1, int(round(x2 * sx)))), min(target, max(dy1 + 1, int(round(y2 * sy))))
        return dx1, dy1, dx2, dy2

    def finish_part(pd, box, rgb_t):
        '''部件收尾:rgb_t 已是精确 (th, tw) 的 [0,1] RGB,与缩放后的 alpha 合成。'''
        dx1, dy1, dx2, dy2 = box
        th, tw = dy2 - dy1, dx2 - dx1
        img = pd['img']
        a = img[..., 3].astype(np.float32) / 255.0
        a_t = smart_resize(a, (th, tw), upscale_interpolation=cv2.INTER_LANCZOS4,
                           downscale_interpolation=cv2.INTER_AREA)
        out_img = np.concatenate([np.clip(rgb_t, 0, 1), a_t[..., None]], axis=2)
        out_img = (out_img * 255.0).clip(0, 255).astype(np.uint8)
        q = dict(pd)
        q['img'] = out_img
        q['xyxy'] = [dx1, dy1, dx2, dy2]
        if pd.get('depth') is not None:
            q['depth'] = smart_resize(pd['depth'], (th, tw),
                                      upscale_interpolation=cv2.INTER_LANCZOS4,
                                      downscale_interpolation=cv2.INTER_AREA)
        return q

    def run_sr(ext, th, tw):
        sr = sr_fn(ext, (th, tw))
        interp = cv2.INTER_AREA if sr.shape[0] >= th and sr.shape[1] >= tw else cv2.INTER_LANCZOS4
        return cv2.resize(sr, (tw, th), interpolation=interp)

    # ---- 1) 目标框与走模型的部件;分组并集单元 ----
    boxes = {tag: target_box(pd) for tag, pd in tag2pinfo.items()}
    sr_tags = [t for t, pd in tag2pinfo.items()
               if sr_fn is not None and pd['img'][..., 3].max() > 7]
    n_sr = len(sr_tags)
    units = [{'tags': [t]} for t in sr_tags]
    if sr_tags and grouping_enabled():
        units = []
        by_layer = {}
        for t in sr_tags:
            by_layer.setdefault(_group_key(t), []).append(t)
        for base, tags in by_layer.items():
            if len(tags) == 1:
                units.append({'tags': tags})
                continue
            x1 = min(tag2pinfo[t]['xyxy'][0] for t in tags)
            y1 = min(tag2pinfo[t]['xyxy'][1] for t in tags)
            x2 = max(tag2pinfo[t]['xyxy'][2] for t in tags)
            y2 = max(tag2pinfo[t]['xyxy'][3] for t in tags)
            union = (x2 - x1) * (y2 - y1)
            ssum = sum((tag2pinfo[t]['xyxy'][2] - tag2pinfo[t]['xyxy'][0]) *
                       (tag2pinfo[t]['xyxy'][3] - tag2pinfo[t]['xyxy'][1]) for t in tags)
            if union > _GROUP_WASTE * ssum:
                units.extend({'tags': [t]} for t in tags)   # 分散层:不值得并集
            else:
                units.append({'tags': tags, 'origin': (x1, y1), 'base': base})

    # ---- 2) 执行:组单元拼并集画布一次推理;其余逐部件(与旧行为一致) ----
    out = {}
    done = 0
    for unit in units:
        tags = unit['tags']
        if 'origin' not in unit:
            t = tags[0]
            pd = tag2pinfo[t]
            done += 1
            note(f'部件 {done}/{n_sr}')
            dx1, dy1, dx2, dy2 = boxes[t]
            th, tw = dy2 - dy1, dx2 - dx1
            img = pd['img']
            a = img[..., 3].astype(np.float32) / 255.0
            rgb = img[..., :3].astype(np.float32) / 255.0
            ext = extend_rgb_under_alpha(rgb, a)
            out[t] = finish_part(pd, boxes[t], run_sr(ext, th, tw))
            continue
        ox, oy = unit['origin']
        k = len(tags)
        done += k
        note(f'部件 {done}/{n_sr} · {unit["base"]}({k}件合并)')
        # 组画布(源分辨率):各部件贴回相对位置,透明间隙由 bleed 互相供色
        cw = max(tag2pinfo[t]['xyxy'][2] for t in tags) - ox
        ch = max(tag2pinfo[t]['xyxy'][3] for t in tags) - oy
        canvas = np.zeros((ch, cw, 4), np.float32)
        for t in tags:
            x1, y1, x2, y2 = tag2pinfo[t]['xyxy']
            img = tag2pinfo[t]['img']
            h, w = min(y2 - y1, img.shape[0]), min(x2 - x1, img.shape[1])
            patch = img[:h, :w].astype(np.float32) / 255.0
            canvas[y1 - oy:y1 - oy + h, x1 - ox:x1 - ox + w] = patch
        ext = extend_rgb_under_alpha(canvas[..., :3], canvas[..., 3])
        # 组目标框 = 各部件目标框的并集(含四舍五入余量,部件相对位置精确落位)
        ux1 = min(boxes[t][0] for t in tags)
        uy1 = min(boxes[t][1] for t in tags)
        ux2 = max(boxes[t][2] for t in tags)
        uy2 = max(boxes[t][3] for t in tags)
        sr = run_sr(ext, uy2 - uy1, ux2 - ux1)
        del canvas
        for t in tags:
            dx1, dy1, dx2, dy2 = boxes[t]
            th, tw = dy2 - dy1, dx2 - dx1
            # 从组结果裁出该部件区域(相对组框),缩到精确尺寸
            rgb_t = sr[dy1 - uy1:dy1 - uy1 + th, dx1 - ux1:dx1 - ux1 + tw]
            if rgb_t.shape[:2] != (th, tw):
                rgb_t = cv2.resize(rgb_t, (tw, th),
                                   interpolation=cv2.INTER_AREA if sr.shape[0] >= th else cv2.INTER_LANCZOS4)
            out[t] = finish_part(tag2pinfo[t], boxes[t], rgb_t.copy())
        del sr

    # ---- 3) 不走模型的部件(Lanczos/透明) ----
    for tag, pd in tag2pinfo.items():
        if tag in out:
            continue
        dx1, dy1, dx2, dy2 = boxes[tag]
        q = dict(pd)
        q['img'] = resize_rgba_premult(pd['img'], (dy2 - dy1, dx2 - dx1))
        q['xyxy'] = [dx1, dy1, dx2, dy2]
        if pd.get('depth') is not None:
            q['depth'] = smart_resize(pd['depth'], (dy2 - dy1, dx2 - dx1),
                                      upscale_interpolation=cv2.INTER_LANCZOS4,
                                      downscale_interpolation=cv2.INTER_AREA)
        out[tag] = q
    return out


def upscale_rgba(layers, fullpage, target, sr_fn):
    '''逐层 RGBA:RGB 走 sr_fn,alpha 单独 LANCZOS4/AREA,坐标按 bbox 贴回。'''
    src_h, src_w = fullpage.shape[:2]
    tx, ty = target / float(src_w), target / float(src_h)

    def process(img):
        h, w = img.shape[:2]
        a = img[..., 3].astype(np.float32) / 255.0
        a_t = smart_resize(a, (target, target),
                           upscale_interpolation=cv2.INTER_LANCZOS4,
                           downscale_interpolation=cv2.INTER_AREA)
        out_rgb = np.zeros((target, target, 3), np.float32)
        if a.max() > 0.03:
            mask = (a > 0.03).astype(np.uint8)
            ys, xs = np.where(mask > 0)
            m = 8
            y0, y1 = max(0, ys.min() - m), min(h, ys.max() + 1 + m)
            x0, x1 = max(0, xs.min() - m), min(w, xs.max() + 1 + m)
            rgb = img[y0:y1, x0:x1, :3].astype(np.float32) / 255.0
            ext = extend_rgb_under_alpha(rgb, a[y0:y1, x0:x1])
            tw = max(1, int(round((x1 - x0) * tx)))
            th = max(1, int(round((y1 - y0) * ty)))
            sr = sr_fn(ext, (th, tw))
            interp = cv2.INTER_AREA if sr.shape[0] >= th and sr.shape[1] >= tw else cv2.INTER_LANCZOS4
            rgb_t = cv2.resize(sr, (tw, th), interpolation=interp)
            dx0, dy0 = int(round(x0 * tx)), int(round(y0 * ty))
            dx1, dy1 = min(target, dx0 + tw), min(target, dy0 + th)
            out_rgb[dy0:dy1, dx0:dx1] = rgb_t[:dy1 - dy0, :dx1 - dx0]
        out = np.concatenate([np.clip(out_rgb, 0, 1), a_t[..., None]], axis=2)
        return (out * 255.0).clip(0, 255).astype(np.uint8)

    return {tag: process(img) for tag, img in layers.items()}, process(fullpage)
