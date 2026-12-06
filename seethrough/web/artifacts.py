"""CPU image previews and existing artifact formats; imported lazily by workers."""
import json
import logging
import os
import os.path as osp
import re

import numpy as np
from PIL import Image

from .jobs import fatal_cuda_error as _fatal_cuda_error

LOGGER = logging.getLogger('seethrough.web.artifacts')


def stage_preview_layers(job, layers, fullpage, srcname):
    '''阶段 1 中间结果:整页重建图(模型输出,画面正确)+ 图层缩略图拼板
    同时把每个图层按插入序落盘到 out/stage1_layers/<srcname>/,供图层查看器使用
    注:精确 z 序要等深度阶段的 depth_median,查看器叠加顺序为插入序(最终排序见 PSD)'''
    layer_dir = osp.join(job['dir'], 'out', 'stage1_layers', srcname)
    os.makedirs(layer_dir, exist_ok=True)
    manifest = []
    thumbs = []
    idx = 0
    for tag, arr in layers.items():
        if arr.ndim == 2 or arr.shape[-1] < 4:
            continue
        safe = re.sub(r'[^A-Za-z0-9_-]+', '_', tag).strip('_') or 'layer'
        fname = f'{idx:02d}_{safe}.png'
        Image.fromarray(arr, 'RGBA').save(osp.join(layer_dir, fname))
        manifest.append({'i': idx, 'tag': tag, 'file': fname})
        ti = Image.fromarray(arr, 'RGBA')
        ti.thumbnail((180, 180))
        thumbs.append(ti)
        idx += 1
    with open(osp.join(layer_dir, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False)
    prev = Image.fromarray(fullpage, 'RGBA')
    prev.thumbnail((900, 900), Image.LANCZOS)
    prev_name = f'stage1_{srcname}.png'
    prev.save(osp.join(job['dir'], 'out', prev_name))
    entry = {'name': f'{srcname} · 阶段1 整页重建 + 图层({len(thumbs)})',
             'src': srcname,
             'preview': f'/runs/{job["id"]}/out/{prev_name}',
             'viewer': f'/viewer/{job["id"]}/{srcname}'}
    if thumbs:
        cols, cell = 4, 190
        rows = (len(thumbs) + cols - 1) // cols
        sheet = Image.new('RGBA', (cols * cell, rows * cell), (24, 24, 28, 255))
        for i, ti in enumerate(thumbs):
            x, y = (i % cols) * cell + (cell - ti.width) // 2, (i // cols) * cell + (cell - ti.height) // 2
            sheet.alpha_composite(ti, (x, y))
        sheet_name = f'stage1_{srcname}_sheet.png'
        sheet.convert('RGB').save(osp.join(job['dir'], 'out', sheet_name))
        entry['sheet'] = f'/runs/{job["id"]}/out/{sheet_name}'
    return entry


def stage_preview_depth(job, depths, srcname):
    '''阶段 2 中间结果:深度拼板(显示用逐图归一化)+ 全分辨率原始深度落盘(供查看器对照)
    落盘的是 run_depth 原始 uint8 深度(未逐层拉伸),保持层间可比性'''
    depth_dir = osp.join(job['dir'], 'out', 'stage2_depths', srcname)
    os.makedirs(depth_dir, exist_ok=True)
    manifest = []
    thumbs = []
    idx = 0
    for tag in sorted(depths):
        d = np.asarray(depths[tag], dtype=np.uint8)
        safe = re.sub(r'[^A-Za-z0-9_-]+', '_', tag).strip('_') or 'layer'
        fname = f'{idx:02d}_{safe}.png'
        Image.fromarray(d, 'L').save(osp.join(depth_dir, fname))
        manifest.append({'i': idx, 'tag': tag, 'file': fname})
        vis = d.astype(np.float32)
        if vis.max() > vis.min():
            vis = (vis - vis.min()) / (vis.max() - vis.min())
        ti = Image.fromarray((vis * 255).astype(np.uint8), 'L').convert('RGB')
        ti.thumbnail((180, 180))
        thumbs.append(ti)
        idx += 1
    if not thumbs:
        return None
    with open(osp.join(depth_dir, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False)
    cols, cell = 4, 190
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * cell, rows * cell), (24, 24, 28))
    for i, ti in enumerate(thumbs):
        sheet.paste(ti, ((i % cols) * cell + (cell - ti.width) // 2,
                         (i // cols) * cell + (cell - ti.height) // 2))
    name = f'stage2_{srcname}.png'
    sheet.save(osp.join(job['dir'], 'out', name))
    return {'name': f'{srcname} · 阶段2 深度({len(thumbs)})',
            'src': srcname,
            'preview': f'/runs/{job["id"]}/out/{name}',
            'viewer': f'/viewer/{job["id"]}/{srcname}#depth',
            'vlabel': '深度对照'}


def stage_preview_hair(job, hair, srcname):
    '''阶段 3 子产物:头发前后拆分预览(hairb 打底 + hairf 叠加,裁到头发区域)'''
    if not hair:
        return None
    w = max(e['xyxy'][2] for e in hair)
    h = max(e['xyxy'][3] for e in hair)
    canvas = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    for e in hair:
        if e['img'].ndim == 3 and e['img'].shape[-1] == 4:
            canvas.alpha_composite(Image.fromarray(e['img'], 'RGBA'),
                                   (e['xyxy'][0], e['xyxy'][1]))
    prev = canvas.copy()
    prev.thumbnail((1200, 1200), Image.LANCZOS)
    name = f'stage3_{srcname}_hair.png'
    prev.save(osp.join(job['dir'], 'out', name))
    return {'name': f'{srcname} · 头发前后拆分(hairb/hairf)',
            'src': srcname,
            'preview': f'/runs/{job["id"]}/out/{name}'}


def stage_preview_parts(job, zparts, srcname, subdir='stage3_parts', frame=None):
    '''阶段 3 子产物:最终 z 序部件落盘(RGBA + 自身深度)+ manifest + z 序清单
    仅落盘供部件查看器使用,不单独生成结果条目(z 序清单随盘保留,前端不展示)
    subdir='stage3_parts_nosr' 时落盘 SR 对比用的 before(Lanczos4)部件集
    frame=(src_h, src_w) 时另写 frame.json:推理画布尺寸,按需导出(deferred)
    读取;旧任务无此文件,不提供按需导出入口'''
    if not zparts:
        return None
    pdir = osp.join(job['dir'], 'out', subdir, srcname)
    os.makedirs(pdir, exist_ok=True)
    manifest = []
    zlines = [f'# {srcname} 拆分部件 z 序(自远及近,即 PSD 图层叠放序)',
              '# 序号  tag  depth_median  画布区域 xyxy']
    for i, p in enumerate(zparts):
        safe = re.sub(r'[^A-Za-z0-9_-]+', '_', p['tag']).strip('_') or 'part'
        fname = f'{i:02d}_{safe}.png'
        dname = f'{i:02d}_{safe}_d.png'
        Image.fromarray(p['img'], 'RGBA').save(osp.join(pdir, fname))
        if p.get('dimg') is not None:
            Image.fromarray(p['dimg'], 'L').save(osp.join(pdir, dname))
        manifest.append({'i': i, 'tag': p['tag'], 'file': fname, 'dfile': dname,
                         'median': p['median'], 'xyxy': p['xyxy']})
        zlines.append(f"{i:02d}  {p['tag']:<14} median={p['median']:.3f}  xyxy={p['xyxy']}")
    with open(osp.join(pdir, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False)
    if frame is not None and subdir == 'stage3_parts':
        with open(osp.join(pdir, 'frame.json'), 'w', encoding='utf-8') as f:
            json.dump([int(frame[0]), int(frame[1])], f)
    ztxt = f'stage3_{srcname}_zorder.txt' if subdir == 'stage3_parts' \
        else f'stage3_{srcname}_nosr_zorder.txt'
    with open(osp.join(job['dir'], 'out', ztxt), 'w', encoding='utf-8') as f:
        f.write('\n'.join(zlines) + '\n')
    return None


def build_results(job, outdir, *, psd_names=None):
    '''为指定主 PSD 生成预览；任务首次完成时扫描整个输出目录。'''
    results = []
    psds = psd_names if psd_names is not None else [
        f for f in os.listdir(outdir) if f.lower().endswith('.psd') and not f.endswith('_depth.psd')
    ]
    for psd_name in sorted(psds):
        base = psd_name[:-4]
        r = {
            'name': base,
            'psd': f'/runs/{job["id"]}/out/{psd_name}',
            'depth': f'/runs/{job["id"]}/out/{base}_depth.psd' if osp.exists(osp.join(outdir, base + '_depth.psd')) else None,
            'json': f'/runs/{job["id"]}/out/{base}.psd.json' if osp.exists(osp.join(outdir, base + '.psd.json')) else None,
        }
        if osp.isfile(osp.join(outdir, 'stage3_parts', base, 'manifest.json')):
            r['viewer'] = f'/viewer/{job["id"]}/{base}#parts'
            r['vlabel'] = '部件查看器(z 序)'
        if osp.isfile(osp.join(outdir, 'stage3_parts_nosr', base, 'manifest.json')):
            r['viewer_sr'] = f'/viewer/{job["id"]}/{base}#sr'
        psd_path = osp.join(outdir, psd_name)
        try:
            from psd_tools import PSDImage
            psd = PSDImage.open(psd_path)
            W, H = psd.size
            scale = min(1.0, 900 / max(W, H))
            tw, th = max(1, int(W * scale)), max(1, int(H * scale))

            canvas = np.zeros((H, W, 3), dtype=np.float32)
            acc = np.zeros((H, W, 1), dtype=np.float32)
            thumbs = []
            for layer in psd:
                arr = np.array(layer.composite())
                if arr.ndim == 2 or arr.shape[-1] < 4:
                    continue
                x1, y1, x2, y2 = layer.bbox
                rgb = arr[..., :3].astype(np.float32)
                a = arr[..., 3:].astype(np.float32) / 255
                canvas[y1:y2, x1:x2] = canvas[y1:y2, x1:x2] * (1 - a) + rgb * a
                acc[y1:y2, x1:x2] = np.clip(acc[y1:y2, x1:x2] + a, 0, 1)
                t = np.concatenate([rgb, a * 255], axis=2).clip(0, 255).astype(np.uint8)
                ti = Image.fromarray(t, 'RGBA')
                ti.thumbnail((180, 180))
                thumbs.append((layer.name, ti))
            comp = np.concatenate([canvas, acc * 255], axis=2).clip(0, 255).astype(np.uint8)
            prev = Image.fromarray(comp, 'RGBA').resize((tw, th), Image.LANCZOS)
            prev_name = f'preview_{base}.png'
            prev.save(osp.join(outdir, prev_name))
            r['preview'] = f'/runs/{job["id"]}/out/{prev_name}'
            r['layers'] = len(thumbs)

            # 图层拼板(4 列)
            if thumbs:
                cols = 4
                rows = (len(thumbs) + cols - 1) // cols
                cell = 190
                sheet = Image.new('RGBA', (cols * cell, rows * cell), (24, 24, 28, 255))
                for i, (name, ti) in enumerate(thumbs):
                    x, y = (i % cols) * cell + (cell - ti.width) // 2, (i // cols) * cell + (cell - ti.height) // 2
                    sheet.alpha_composite(ti, (x, y))
                sheet_name = f'sheet_{base}.png'
                sheet.convert('RGB').save(osp.join(outdir, sheet_name))
                r['sheet'] = f'/runs/{job["id"]}/out/{sheet_name}'
        except Exception as e:
            if _fatal_cuda_error(e):
                raise
            LOGGER.warning('预览生成失败(%s): %s', base, e)
        results.append(r)
    return results


