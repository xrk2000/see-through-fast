"""HTTP routes for task submission and existing filesystem artifacts."""
import importlib.util
import json
from pathlib import Path

from flask import Blueprint, abort, current_app, jsonify, render_template, request, send_file, url_for

from seethrough.config import normalize_web_config
from .jobs import RESTART_HINT

bp = Blueprint('web', __name__)
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp'}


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
                                        (1536, '1536'), (1792, '1792'), (2048, '2048'), (2560, '2560')],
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


@bp.post('/viewer/<jid>/<srcname>/reorder')
def viewer_reorder(jid, srcname):
    """Re-export existing parts; no engine/model imports and no GPU work."""
    data = request.get_json(force=True, silent=True) or {}
    order = data.get('order') if isinstance(data, dict) else None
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
    import numpy as np
    from PIL import Image
    from psd_tools import PSDImage
    from utils.io_utils import save_psd
    width, height = PSDImage.open(main_path).size
    parts = []
    for index in order:
        item = manifest[index]
        img = np.array(Image.open(_child(root, item['file'])).convert('RGBA'))
        # save_psd consumes the caller's supplied order, not inferred depth values.
        parts.append({'tag': item['tag'], 'img': img, 'xyxy': item['xyxy']})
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
                   order=[manifest[index]['tag'] for index in order])
