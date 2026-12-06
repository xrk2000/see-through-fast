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
from . import project_archive

bp = Blueprint('web', __name__)
IMAGE_EXTENSIONS = set(project_archive.IMAGE_MIMES)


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


def _sr_extra_deps_ready():
    '''SeedVR2 增量运行依赖(rotary_embedding_torch/psutil)是否已装。'''
    from seethrough.sr_seedvr2 import SR_EXTRA_DEPS
    return all(_pkg_available(name) for name in SR_EXTRA_DEPS)


@bp.get('/')
def index():
    # 首屏不等 torch:预热线程还没写好 RECOMMENDATION 时先渲染占位,由前端
    # 拉取 /api/recommend 回填,避免冷启动时首页阻塞数秒。
    rec = current_app.config.get('RECOMMENDATION')
    if rec is None:
        rec, hint = {}, '检测环境中…'
    else:
        hint = (f'已按显存 {rec["vram_gb"]}GB 自动选择推荐配置'
                f'(推理 {rec["resolution"]}'
                f'{" / NF4" if rec["nf4"] else " / bf16"}),可手动修改;导出画布在拆图完成后按需选择')
    image = _default_image()
    initial_image = {'name': image.name, 'url': url_for('web.default_image')} if image else None
    return render_template('index.html', rec=rec, rec_hint=hint, default_image=initial_image,
                           resolutions=[(768, '768(快速)'), (1024, '1024'), (1280, '1280(预览)'),
                                        (1536, '1536'), (2048, '2048(最高)')],
                           depths=[(768, '768(默认)'), (512, '512'), (1024, '1024'), (-1, '跟随推理分辨率')],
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


@bp.get('/api/env')
def env_status():
    '''环境自检:Python 解释器 + CUDA + 模型仓库就绪情况(WebUI 顶端自检条)。只检查,不触发下载。'''
    import platform
    import sys
    from seethrough.model_store import REPO_IDS, resolve_model_dir, resolve_model_source

    cuda = {'available': False, 'gpu': None, 'torch': None, 'error': None}
    try:
        import torch
        cuda['torch'] = torch.__version__
        cuda['available'] = bool(torch.cuda.is_available())
        if cuda['available']:
            cuda['gpu'] = torch.cuda.get_device_name(0)
    except Exception as e:  # 无 torch 的纯 Web 环境也要能返回
        cuda['error'] = str(e)

    model_dir, origin = resolve_model_dir(None)
    model_dir = Path(model_dir)
    names = list(REPO_IDS['modelscope'])
    repos = {
        name: bool((model_dir / name).is_dir() and any((model_dir / name).iterdir()))
        for name in names
    }
    from seethrough import sr_weights
    rec = _recommendation()
    return jsonify(
        python={
            'executable': sys.executable,
            'version': platform.python_version(),
            'venv': sys.prefix != sys.base_prefix,
        },
        cuda=cuda,
        sr={'cugan': sr_weights.cugan_available(),
            # SeedVR2 需要权重 + 增量运行依赖(否则 UI 禁用;提示见前端悬停文案)
            'seedvr2': sr_weights.seedvr2_available() and _sr_extra_deps_ready()},
        model={
            'dir': str(model_dir),
            'origin': origin,
            'source': resolve_model_source(None),
            'repos': repos,
            'nf4_ready': all(repos[n] for n in names if n.endswith('_nf4')),
            'bf16_ready': all(repos[n] for n in names if not n.endswith('_nf4')),
            'recommended_nf4': bool(rec.get('nf4')),
        },
    )


@bp.get('/api/state')
def state():
    jobs = manager()
    return jsonify(jobs=jobs.snapshot(), worker_broken=bool(jobs.worker_broken), worker_error=jobs.worker_broken)


@bp.get('/api/job/<jid>')
def job_detail(jid):
    # log_lines 可调(默认 60;复制日志按钮取 500=日志 deque 上限,即全部)
    try:
        log_lines = int(request.args.get('log_lines', 60))
    except (TypeError, ValueError):
        log_lines = 60
    log_lines = min(max(log_lines, 1), 500)
    job = manager().snapshot(jid, log_lines=log_lines)
    if job is None:
        return jsonify(error='no such job'), 404
    return jsonify(job)


@bp.post('/api/job/<jid>/export')
def job_export(jid):
    '''拆图完成后按需导出:选择目标画布与超分,产物写回该任务的 out 目录。'''
    from .deferred import normalize_export_request
    jobs = manager()
    if jobs.worker_broken:
        return jsonify(error=RESTART_HINT, worker_broken=True), 503
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = request.form.to_dict()
    if not data:
        return jsonify(error='需要 JSON 或表单参数(src/export_size/upscaler)'), 400
    src = str(data.get('src') or '').replace('\\', '/').rsplit('/', 1)[-1]
    try:
        target, upscaler = normalize_export_request(data.get('export_size'), data.get('upscaler'))
    except ValueError as error:
        return jsonify(error=str(error)), 400
    with jobs.lock:
        job = jobs.jobs.get(jid)
    if job is None:
        return jsonify(error='no such job'), 404
    if job.get('kind') == 'export' or job.get('status') != 'done':
        return jsonify(error='任务尚未完成,暂不能导出'), 409
    if src in ('', '.', '..') or not _path(jid, 'out', 'stage3_parts', src, 'frame.json').is_file():
        return jsonify(error='该图片不支持按需导出:需新任务完成拆图(旧任务请重跑)'), 404
    if upscaler != 'off':
        from seethrough import sr_weights
        if upscaler == 'cugan' and not sr_weights.cugan_available():
            return jsonify(error='未下载 Real-CUGAN 权重:运行 download_models 选项 5'), 400
        if upscaler == 'seedvr2' and not sr_weights.seedvr2_available():
            return jsonify(error='未下载 SeedVR2 权重:运行 download_models 选项 6/7'), 400
    try:
        export_job = jobs.new_export_job(job, src, target, upscaler)
        jobs.enqueue(export_job)
    except RuntimeError as error:
        return jsonify(error=str(error), worker_broken=bool(jobs.worker_broken)), 503
    return jsonify(id=export_job['id'], parent=jid)


@bp.get('/runs/<jid>/<path:rel>')
def runs_file(jid, rel):
    path = _path(jid, rel)
    if not path.is_file():
        abort(404)
    image_type = project_archive.IMAGE_MIMES.get(path.suffix.lower())
    response = send_file(path, mimetype=image_type or 'application/octet-stream',
                         as_attachment=image_type is None)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Content-Security-Policy'] = "sandbox; default-src 'none'"
    return response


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
    parts_only = False
    if layers is None:
        # 超分/重采样部件集(如 sample__2048_seedvr2)没有阶段1图层:
        # 回退用部件清单,查看器只开部件模式
        parts = _manifest(jid, srcname, 'stage3_parts')
        if not parts:
            return 'viewer data not found', 404
        layers, parts_only = parts, True
    parts = layers if parts_only else (_manifest(jid, srcname, 'stage3_parts') or [])
    data = {
        'layers': layers,
        'depths': _manifest(jid, srcname, 'stage2_depths') or [],
        'parts': parts,
        'nosr': _manifest(jid, srcname, 'stage3_parts_nosr') or [],
        'parts_only': parts_only,
        'full': {'tag': '整页重建(参考)',
                 'url': url_for('web.runs_file', jid=jid, rel=f'out/stage1_{srcname}.png')},
    }
    return render_template('viewer.html', title=f'{srcname} · 图层查看器', viewer_data=data)


@bp.post('/viewer/<jid>/<srcname>/reorder')
def viewer_reorder(jid, srcname):
    with manager().artifact_lock:
        try:
            return _reorder(jid, srcname)
        except (ValueError, KeyError, TypeError, RecursionError) as error:
            return jsonify(error=f'项目数据或排列无效: {error}'), 400


def _reorder(jid, srcname):
    from . import reorder
    from PIL import Image
    from utils.io_utils import save_psd
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or type(data.get('save', False)) is not bool:
        return jsonify(error='需要 JSON 对象，save 必须为布尔值'), 400
    save = data.get('save', False)
    root = _path(jid, 'out', 'stage3_parts', srcname)
    manifest_path = _child(root, 'manifest.json')
    if not manifest_path.is_file():
        return jsonify(error='未找到部件清单,请先完成一次含拆分导出的任务'), 404
    ordered = reorder.ordered_manifest(reorder.read_json(manifest_path), data)
    main_path = _path(jid, 'out', f'{srcname}.psd')
    if not main_path.is_file():
        return jsonify(error='未找到主 PSD,无法确定导出画布尺寸'), 404
    width, height = reorder.canvas_size(main_path)
    parts = reorder.load_parts(ordered, width, height, not save, lambda name: _child(root, name))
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
    depth_ok = all(p['depth'] is not None for p in parts)
    jobs = manager()
    with reorder.staged_outputs(jobs.runs_dir) as stage:
        save_psd(str(stage(main_path)), parts, height, width)
        if depth_ok:
            depth_path = main_path.with_name(main_path.stem + '_depth.psd')
            save_psd(str(stage(depth_path)), parts, height, width, mode='L', img_key='depth')
        json_path = main_path.with_name(main_path.name + '.json')
        if json_path.is_file():
            meta = reorder.read_json(json_path)
            if not isinstance(meta, dict) or set(meta.get('parts', ())) != set(tags):
                raise ValueError('PSD 元数据与部件清单不匹配')
            meta['parts'] = {tag: meta['parts'][tag] for tag in tags}
            stage(json_path).write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')
        reordered = [dict(item, i=pos) for pos, item in enumerate(ordered)]
        stage(manifest_path).write_text(json.dumps(reordered, ensure_ascii=False), encoding='utf-8')
        ztxt = _path(jid, 'out', f'stage3_{srcname}_zorder.txt')
        if ztxt.is_file():
            lines = [f'# {srcname} 拆分部件 z 序(自远及近,即 PSD 图层叠放序)',
                     '# 序号  tag  depth_median  画布区域 xyxy']
            for pos, item in enumerate(reordered):
                median = item.get('median')
                mtext = f'{median:.3f}' if isinstance(median, (int, float)) else '-'
                lines.append(f"{pos:02d}  {item['tag']:<14} median={mtext}  xyxy={item['xyxy']}")
            stage(ztxt).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    with jobs.lock:
        job = jobs.jobs.get(jid)
    if job is not None:
        final, = jobs.artifacts.build_results(job, str(main_path.parent), psd_names=[main_path.name])
        with jobs.lock:
            results = list(job['results'])
            for idx, item in enumerate(results):
                if item.get('psd') and item.get('name') == srcname:
                    results[idx] = final
                    break
            else:
                results.append(final)
            jobs._update(job, results=results)
    return jsonify(saved=True, depth_psd=depth_ok, order=tags,
                   psd=url_for('web.runs_file', jid=jid, rel=f'out/{main_path.name}'))


@bp.get('/api/project/<jid>')
def project_download(jid):
    '''导出任务项目文件(.stpx = zip 容器: project.json + in/ + out/);不依赖内存中的任务。'''
    with manager().artifact_lock:
        return _download_snapshot(jid)


def _download_snapshot(jid):
    import os
    import tempfile
    import zipfile
    root = _path(jid)
    if not root.is_dir():
        abort(404)
    meta_path = root / 'project.json'
    if not meta_path.is_symlink() and meta_path.is_file() and meta_path.resolve() == meta_path:
        try:
            with meta_path.open('rb') as stream:
                raw = stream.read(project_archive.MAX_PROJECT_JSON_BYTES + 1)
            if len(raw) > project_archive.MAX_PROJECT_JSON_BYTES or not isinstance(json.loads(raw), dict):
                raise ValueError('invalid metadata')
        except (OSError, ValueError, RecursionError):
            return jsonify(error='项目文件元数据损坏或过大,无法导出'), 400
        existing = True
    else:
        existing = False
    input_names = []
    tmp = tempfile.TemporaryFile()
    try:
        with zipfile.ZipFile(tmp, 'w') as zf:
            for directory, dirs, files in os.walk(root):
                folder = Path(directory)
                # Prune junctions as well as symlinks before visiting children.
                dirs[:] = sorted(d for d in dirs if not (folder / d).is_symlink()
                                 and (folder / d).resolve() == folder / d)
                for filename in sorted(files):
                    path = folder / filename
                    if path.is_symlink() or not path.is_file() or path.resolve() != path:
                        continue
                    zf.write(path, path.relative_to(root).as_posix(),
                             compress_type=zipfile.ZIP_STORED if path.suffix.lower() in {'.png', '.psd'}
                             else zipfile.ZIP_DEFLATED)
                    if not existing and folder == root / 'in':
                        input_names.append(filename)
            if not existing:
                meta = {'format': project_archive.PROJECT_FORMAT, 'version': project_archive.PROJECT_VERSION,
                        'id': jid, 'created': time.time(), 'files': input_names, 'cfg': {}}
                zf.writestr('project.json', json.dumps(meta, ensure_ascii=False))
        tmp.seek(0)
        return send_file(tmp, mimetype='application/zip', as_attachment=True,
                         download_name=f'see-through-{jid}.stpx')
    except BaseException:
        tmp.close()
        raise


@bp.post('/api/import')
def project_import():
    '''导入项目文件(.stpx/.zip):校验后解压到新任务目录并注册为已完成任务。'''
    import shutil
    import struct
    import zipfile
    import zlib
    from werkzeug.exceptions import RequestEntityTooLarge

    jobs = manager()
    if jobs._closing:
        return jsonify(error='任务队列已关闭'), 503
    partial = None
    try:
        with project_archive.project_upload(request) as upload, project_archive.open_project(upload.stream) as (zf, meta):
            jid = time.strftime('%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:12]
            target = jobs.runs_dir / jid
            target.mkdir(parents=True)
            partial = target  # Only clean a directory we successfully created.
            project_archive.extract_project(zf, target)
            original_id = meta.get('id')
            meta['id'] = jid
            if original_id and original_id != jid:
                meta['original_id'] = original_id
            encoded = json.dumps(meta, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
            if len(encoded) > project_archive.MAX_PROJECT_JSON_BYTES:
                raise project_archive.InvalidProject('项目元数据过大')
            (target / 'project.json').write_bytes(encoded)
            job = {
                'id': jid, 'status': 'done', 'cfg': meta['cfg'], 'files': meta['files'],
                'stage': '已导入', 'progress': 100, 'log': deque(maxlen=500),
                'results': project_archive.existing_results(jid, target / 'out'),
                'dir': str(target), 't0': meta.get('t0'), 't1': meta.get('t1'),
                'error': '', 'memory': meta.get('memory'),
            }
            name = upload.filename.replace('\\', '/').rsplit('/', 1)[-1]
            jobs.log(job, f'[webui] 已导入项目 {name}(原任务 {original_id or jid})')
        try:
            jobs.add_job(job)
        except RuntimeError as error:
            return jsonify(error=str(error)), 503
        partial = None
        return jsonify(id=jid, files=job['files'])
    except RequestEntityTooLarge:
        return jsonify(error='项目上传请求超过上限'), 413
    except project_archive.InvalidProject as error:
        return jsonify(error=str(error)), 400
    except (OSError, ValueError, RuntimeError, EOFError, struct.error, zipfile.BadZipFile, zlib.error):
        return jsonify(error='项目文件损坏或无法导入'), 400
    finally:
        if partial is not None:
            shutil.rmtree(partial)
