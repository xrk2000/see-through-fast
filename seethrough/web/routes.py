"""HTTP routes for task submission and existing filesystem artifacts."""
import importlib.util
from collections import deque
import json
from pathlib import Path
import time
import uuid

from flask import Blueprint, abort, current_app, jsonify, render_template, request, send_file, url_for

from seethrough.config import normalize_web_config
from .jobs import RESTART_HINT

bp = Blueprint('web', __name__)
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp'}
PROJECT_FORMAT = 'see-through-project'
PROJECT_VERSION = 1
PROJECT_EXTENSIONS = {'.stpx', '.zip'}
PROJECT_MAX_BYTES = 4 * 2**30


def _default_image():
    configured = current_app.config.get('DEFAULT_IMAGE')
    if configured:
        path = Path(configured)
        try:
            if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file():
                return path
        except OSError:
            pass
    return None


@bp.get('/examples/<path:name>')
def example_file(name):
    '''仓库 examples/ 目录下的官方示例图;非任务产物,只读。'''
    root = (Path(current_app.config['PROJECT_ROOT'])/'examples').resolve()
    path = (root/name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        abort(404)
    return send_file(path)


@bp.get('/api/default-image')
def default_image():
    path = _default_image()
    if path is None:
        abort(404)
    try:
        return send_file(path)
    except OSError:
        # The file may disappear between rendering the page and this request.
        abort(404)


def manager():
    return current_app.extensions['seethrough_jobs']


def _path(jid, *parts):
    if jid in ('', '.', '..') or '/' in jid or '\\' in jid:
        abort(404)
    base = manager().runs_dir.resolve()
    job_root = (base / jid).resolve()
    if job_root.parent != base:
        abort(404)
    result = job_root.joinpath(*parts).resolve()
    if not result.is_relative_to(job_root):
        abort(404)
    return result


def _child(base, name):
    result = (base / name).resolve()
    if not result.is_relative_to(base.resolve()):
        abort(404)
    return result


def _recommendation():
    if 'RECOMMENDATION' not in current_app.config:
        from seethrough.runtime.hardware import recommend_config, nf4_supported
        rec = dict(recommend_config())
        if rec.get('nf4') and not nf4_supported():
            rec['nf4'] = False
        current_app.config['RECOMMENDATION'] = rec
    return dict(current_app.config['RECOMMENDATION'])


def _pkg_available(name):
    return importlib.util.find_spec(name) is not None


@bp.get('/')
def index():
    rec = _recommendation()
    hint = (f'已按显存 {rec["vram_gb"]}GB 自动选择推荐配置'
            f'(推理 {rec["resolution"]} / 导出 {rec["export_size"]}'
            f'{" / NF4" if rec["nf4"] else " / bf16"}),可手动修改')
    image = _default_image()
    initial_image = {'name': image.name, 'url': url_for('web.default_image')} if image else None
    return render_template('index.html', rec=rec, rec_hint=hint, default_image=initial_image,
                           resolutions=[(768, '768(快速)'), (1024, '1024'), (1280, '1280(预览)'),
                                        (1536, '1536'), (2048, '2048(最高)')],
                           exports=[(2048, '2048'), (1024, '1024'), (0, '同推理分辨率')],
                           depths=[(768, '768(默认)'), (512, '512'), (1024, '1024'), (-1, '跟随画布')],
                           sage_state='已装' if _pkg_available('sageattention') else '未装→回退 auto',
                           flash_state='已装' if _pkg_available('flash_attn') else '未装→回退 auto')


@bp.post('/api/submit')
def submit():
    jobs = manager()
    if jobs.worker_broken:
        return jsonify(error=RESTART_HINT, worker_broken=True), 503
    try:
        cfg = normalize_web_config(request.form)
    except ValueError as error:
        return jsonify(error=str(error)), 400
    files = [item for item in request.files.getlist('files') if item and item.filename]
    if not files:
        return jsonify(error='未选择图片'), 400
    names = [item.filename.replace('\\', '/').rsplit('/', 1)[-1] for item in files]
    if any(name in ('', '.', '..') for name in names) or len(set(names)) != len(names):
        return jsonify(error='图片文件名无效或重复'), 400
    if any(Path(name).suffix.lower() not in IMAGE_EXTENSIONS for name in names):
        return jsonify(error='仅支持 png / jpg / jpeg / webp 图片'), 400
    try:
        job = jobs.new_job(cfg, names)
        for upload, name in zip(files, names):
            upload.save(Path(job['dir']) / 'in' / name)
        jobs.enqueue(job)
    except RuntimeError as error:
        return jsonify(error=str(error), worker_broken=bool(jobs.worker_broken)), 503
    except OSError as error:
        return jsonify(error=f'无法保存图片: {error}'), 400
    return jsonify(id=job['id'])


@bp.get('/api/recommend')
def recommend():
    from seethrough.runtime.hardware import recommend_config
    return jsonify(recommend_config())


@bp.get('/api/state')
def state():
    jobs = manager()
    return jsonify(jobs=jobs.snapshot(), worker_broken=bool(jobs.worker_broken), worker_error=jobs.worker_broken)


@bp.get('/api/job/<jid>')
def job_detail(jid):
    job = manager().snapshot(jid, log_lines=60)
    if job is None:
        return jsonify(error='no such job'), 404
    return jsonify(job)


@bp.get('/runs/<jid>/<path:rel>')
def runs_file(jid, rel):
    path = _path(jid, rel)
    if not path.is_file():
        abort(404)
    return send_file(path)


def _manifest(jid, srcname, folder):
    if srcname in ('.', '..'):
        abort(404)
    path = _path(jid, 'out', folder, srcname, 'manifest.json')
    if not path.is_file():
        return None
    with path.open(encoding='utf-8') as stream:
        items = json.load(stream)
    for item in items:
        item['url'] = url_for('web.runs_file', jid=jid, rel=f'out/{folder}/{srcname}/{item["file"]}')
        if folder == 'stage3_parts':
            item['durl'] = (url_for('web.runs_file', jid=jid, rel=f'out/{folder}/{srcname}/{item["dfile"]}')
                            if item.get('dfile') else None)
    return items


@bp.get('/viewer/<jid>/<srcname>')
def viewer(jid, srcname):
    layers = _manifest(jid, srcname, 'stage1_layers')
    if layers is None:
        return 'viewer data not found', 404
    data = {
        'layers': layers,
        'depths': _manifest(jid, srcname, 'stage2_depths') or [],
        'parts': _manifest(jid, srcname, 'stage3_parts') or [],
        'full': {'tag': '整页重建(参考)',
                 'url': url_for('web.runs_file', jid=jid, rel=f'out/stage1_{srcname}.png')},
    }
    return render_template('viewer.html', title=f'{srcname} · 图层查看器', viewer_data=data)


def _parts_from_order(root, manifest, order):
    import numpy as np
    from PIL import Image
    parts = []
    for index in order:
        item = manifest[index]
        img = np.array(Image.open(_child(root, item['file'])).convert('RGBA'))
        depth = None
        dfile = item.get('dfile')
        if dfile:
            dpath = _child(root, dfile)
            if dpath.is_file():
                depth = np.array(Image.open(dpath).convert('L'))
        parts.append({'tag': item['tag'], 'img': img, 'depth': depth, 'xyxy': item['xyxy'],
                      'median': item.get('median')})
    return parts


@bp.post('/viewer/<jid>/<srcname>/reorder')
def viewer_reorder(jid, srcname):
    """Re-export existing parts, or write the z order back into the original project; no GPU work."""
    data = request.get_json(force=True, silent=True) or {}
    order = data.get('order') if isinstance(data, dict) else None
    save = bool(data.get('save')) if isinstance(data, dict) else False
    root = _path(jid, 'out', 'stage3_parts', srcname)
    manifest_path = root / 'manifest.json'
    if not manifest_path.is_file():
        return jsonify(error='未找到部件清单,请先完成一次含拆分导出的任务'), 404
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (not isinstance(order, list) or not all(type(index) is int for index in order)
            or sorted(order) != list(range(len(manifest)))):
        return jsonify(error='order 必须是部件索引的完整排列'), 400
    main_path = _path(jid, 'out', f'{srcname}.psd')
    if not main_path.is_file():
        return jsonify(error='未找到主 PSD,无法确定导出画布尺寸'), 404
    from PIL import Image
    from psd_tools import PSDImage
    from utils.io_utils import save_psd
    width, height = PSDImage.open(main_path).size
    parts = _parts_from_order(root, manifest, order)
    # save_psd consumes the caller's supplied order, not inferred depth values.
    tags = [p['tag'] for p in parts]
    if not save:
        filename = f'stage3_{srcname}_adjusted.psd'
        save_psd(str(_path(jid, 'out', filename)), parts, height, width, pad_to_canvas=True)
        composite = Image.new('RGBA', (width, height), (0, 0, 0, 0))
        for part in parts:
            composite.alpha_composite(Image.fromarray(part['img'], 'RGBA'),
                                      (part['xyxy'][0], part['xyxy'][1]))
        composite.thumbnail((900, 900), Image.LANCZOS)
        preview_name = f'stage3_{srcname}_adjusted.png'
        composite.save(_path(jid, 'out', preview_name))
        return jsonify(psd=url_for('web.runs_file', jid=jid, rel=f'out/{filename}'),
                       preview=url_for('web.runs_file', jid=jid, rel=f'out/{preview_name}'),
                       order=tags)
    # 保存: 把当前 z 序写回原项目(表示与 dump_psd_outputs 一致,仅顺序变化)
    save_psd(str(main_path), parts, height, width, pad_to_canvas=False)
    depth_ok = all(p['depth'] is not None for p in parts)
    if depth_ok:
        # 与 dump_psd_outputs 命名一致: <src>.psd -> <src>_depth.psd
        depth_path = main_path.with_name(main_path.stem + '_depth.psd')
        save_psd(str(depth_path), [{'tag': p['tag'], 'img': p['depth'], 'xyxy': p['xyxy']} for p in parts],
                 height, width, mode='L', pad_to_canvas=False)
    json_path = main_path.with_name(main_path.name + '.json')
    if json_path.is_file():
        meta = json.loads(json_path.read_text(encoding='utf-8'))
        old_parts = meta.get('parts')
        if isinstance(old_parts, dict) and all(p['tag'] in old_parts for p in parts):
            meta['parts'] = {p['tag']: old_parts[p['tag']] for p in parts}
            from utils.io_utils import dict2json
            dict2json(meta, str(json_path))
    reordered = []
    for pos, index in enumerate(order):
        item = dict(manifest[index])
        item['i'] = pos
        reordered.append(item)
    manifest_path.write_text(json.dumps(reordered, ensure_ascii=False), encoding='utf-8')
    ztxt = _path(jid, 'out', f'stage3_{srcname}_zorder.txt')
    if ztxt.is_file():
        lines = [f'# {srcname} 拆分部件 z 序(自远及近,即 PSD 图层叠放序)',
                 '# 序号  tag  depth_median  画布区域 xyxy']
        for pos, item in enumerate(reordered):
            median = item.get('median')
            mtext = f'{median:.3f}' if isinstance(median, (int, float)) else '-'
            lines.append(f"{pos:02d}  {item['tag']:<14} median={mtext}  xyxy={item['xyxy']}")
        ztxt.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    jobs = manager()
    with jobs.lock:
        job = jobs.jobs.get(jid)
        if job is not None:
            finals = jobs.artifacts.build_results(job, str(Path(job['dir']) / 'out'))
            previews = [r for r in job['results'] if 'preview' in r or 'viewer' in r]
            jobs._update(job, results=previews + finals)
    return jsonify(saved=True, depth_psd=depth_ok, order=tags,
                   psd=url_for('web.runs_file', jid=jid, rel=f'out/{main_path.name}'))


@bp.get('/api/project/<jid>')
def project_download(jid):
    '''导出任务项目文件(.stpx = zip 容器: project.json + in/ + out/);不依赖内存中的任务。'''
    import tempfile
    import zipfile
    root = _path(jid)
    if not root.is_dir():
        abort(404)
    meta_path = root / 'project.json'
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            meta = None
        if not isinstance(meta, dict):
            return jsonify(error='项目文件元数据损坏,无法导出'), 400
        existing = True
    else:
        in_dir = root / 'in'
        existing = False
        meta = {'format': PROJECT_FORMAT, 'version': PROJECT_VERSION, 'id': jid,
                'created': time.time(),
                'files': [p.name for p in sorted(in_dir.iterdir()) if p.is_file()] if in_dir.is_dir() else [],
                'cfg': {}}
    tmp = tempfile.TemporaryFile()
    with zipfile.ZipFile(tmp, 'w') as zf:
        for p in sorted(root.rglob('*')):
            if p.is_file():
                zf.write(p, p.relative_to(root).as_posix(),
                         compress_type=zipfile.ZIP_STORED if p.suffix.lower() in {'.png', '.psd'}
                         else zipfile.ZIP_DEFLATED)
        if not existing:
            zf.writestr('project.json', json.dumps(meta, ensure_ascii=False))
    tmp.seek(0)
    return send_file(tmp, mimetype='application/zip', as_attachment=True,
                     download_name=f'see-through-{jid}.stpx')


@bp.post('/api/import')
def project_import():
    '''导入项目文件(.stpx/.zip):校验后解压到新任务目录并注册为已完成任务。'''
    import os
    import tempfile
    import zipfile
    upload = request.files.get('project')
    if upload is None or not upload.filename:
        return jsonify(error='未选择项目文件'), 400
    name = upload.filename.replace('\\', '/').rsplit('/', 1)[-1]
    if Path(name).suffix.lower() not in PROJECT_EXTENSIONS:
        return jsonify(error='仅支持项目文件(.stpx / .zip)'), 400
    jobs = manager()
    if jobs._closing:
        return jsonify(error='任务队列已关闭'), 503
    tmp = tempfile.NamedTemporaryFile(delete=False)
    try:
        upload.save(tmp)
        tmp.close()
        try:
            with zipfile.ZipFile(tmp.name) as zf:
                members = zf.namelist()
                if 'project.json' not in members:
                    return jsonify(error='不是有效项目文件: 缺少 project.json'), 400
                total = 0
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    if info.filename.startswith('/') or '..' in Path(info.filename).parts:
                        return jsonify(error=f'项目文件包含非法路径: {info.filename}'), 400
                    total += info.file_size
                    if total > PROJECT_MAX_BYTES:
                        return jsonify(error='项目文件过大(上限 4 GiB)'), 400
                try:
                    meta = json.loads(zf.read('project.json'))
                except ValueError:
                    return jsonify(error='project.json 已损坏'), 400
                if (not isinstance(meta, dict) or meta.get('format') != PROJECT_FORMAT
                        or meta.get('version') != PROJECT_VERSION
                        or not isinstance(meta.get('files'), list) or not meta['files']
                        or not all(type(item) is str for item in meta['files'])
                        or not isinstance(meta.get('cfg'), dict)):
                    return jsonify(error='不是有效项目文件: project.json 字段无效'), 400
                jid = time.strftime('%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]
                target_dir = jobs.runs_dir / jid
                target_dir.mkdir(parents=True)
                zf.extractall(target_dir)
                (target_dir / 'in').mkdir(exist_ok=True)
                (target_dir / 'out').mkdir(exist_ok=True)
                original_id = meta.get('id')
                meta['id'] = jid
                if original_id and original_id != jid:
                    meta['original_id'] = original_id
                from utils.io_utils import dict2json
                dict2json(meta, str(target_dir / 'project.json'))
                job = {
                    'id': jid, 'status': 'done', 'cfg': dict(meta['cfg']), 'files': list(meta['files']),
                    'stage': '已导入', 'progress': 100, 'log': deque(maxlen=500), 'results': [],
                    'dir': str(target_dir), 't0': meta.get('t0'), 't1': meta.get('t1'),
                    'error': '', 'memory': meta.get('memory'),
                }
                job['results'] = jobs.artifacts.build_results(job, str(target_dir / 'out'))
                jobs.add_job(job)
                jobs.log(job, f'[webui] 已导入项目 {name}(原任务 {original_id or jid})')
                return jsonify(id=jid, files=job['files'])
        except (OSError, zipfile.BadZipFile, ValueError):
            return jsonify(error='不是有效的项目文件(zip 已损坏)'), 400
    except (OSError, ValueError) as error:
        return jsonify(error=f'项目导入失败: {error}'), 400
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
