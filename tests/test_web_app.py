"""Factory, static resources and legacy artifact routes without a server or GPU."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from seethrough.web import JobManager, create_app

REC = {'vram_gb': 16, 'nf4': True, 'resolution': 1536, 'export_size': 2048}


@pytest.fixture
def app(tmp_path):
    return create_app({'testing': True, 'project_root': tmp_path, 'recommendation': REC})


def test_factory_isolated_managers_and_no_directory_creation(tmp_path):
    one = create_app({'project_root': tmp_path/'one'})
    two = create_app({'project_root': tmp_path/'two'})
    first, second = one.extensions['seethrough_jobs'], two.extensions['seethrough_jobs']
    assert first is not second and first.jobs is not second.jobs
    assert first._engine is None and first._worker is None
    assert not (tmp_path/'one').exists() and not (tmp_path/'two').exists()
    assert first.runs_dir == tmp_path/'one'/'webui_runs'


def test_injected_manager_and_object_settings(tmp_path):
    factory = Mock(side_effect=AssertionError('Engine must be lazy'))
    manager = JobManager(tmp_path/'storage', engine_factory=factory)
    settings = SimpleNamespace(project_root=tmp_path, runs_dir='relative-runs', testing=True)
    app = create_app(settings, manager)
    assert app.extensions['seethrough_jobs'] is manager
    assert app.testing
    assert not manager.runs_dir.exists()
    factory.assert_not_called()


def test_import_and_creation_do_not_touch_torch_threads_or_directories(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = r'''
import builtins, pathlib, sys, threading
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == 'torch' or name.startswith('torch.') or name == 'run_infer':
        raise AssertionError('Unexpected heavyweight import: ' + name)
    return original(name, *args, **kwargs)
with patch('builtins.__import__', guarded), patch.object(pathlib.Path, 'mkdir', side_effect=AssertionError('mkdir')), patch('os.makedirs', side_effect=AssertionError('makedirs')), patch.object(threading.Thread, 'start', side_effect=AssertionError('worker started')):
    import webui
    from seethrough.web import create_app
    app = create_app({'project_root': sys.argv[2]})
    assert app.extensions['seethrough_jobs']._engine is None
    assert 'torch' not in sys.modules and 'run_infer' not in sys.modules
print('side-effect-free')
'''
    completed = subprocess.run([sys.executable, '-B', '-c', script, str(root), str(tmp_path/'uncreated')],
                               cwd=tmp_path, capture_output=True, text=True, timeout=20)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert 'side-effect-free' in completed.stdout
    assert not (tmp_path/'uncreated').exists()


def test_index_uses_templates_and_static_resources(app):
    client = app.test_client()
    response = client.get('/')
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert '<option value="1536" selected>' in html
    assert '<option value="1280"' in html and '<option value="2048"' in html
    assert 'id="nf4" checked' in html
    assert '/static/index.css' in html and '/static/index.js' in html
    assert '<style>' not in html
    assert '__RES_OPTS__' not in html
    for asset in ('index.js', 'viewer.js', 'index.css', 'viewer.css'):
        result = client.get('/static/'+asset)
        assert result.status_code == 200
        assert result.data
    assert not app.extensions['seethrough_jobs'].runs_dir.exists()


def test_recommend_route_calls_lazy_hardware_provider(app, monkeypatch):
    from seethrough.runtime import hardware
    recommend = Mock(return_value=REC)
    monkeypatch.setattr(hardware, 'recommend_config', recommend)
    assert app.test_client().get('/api/recommend').get_json() == REC
    recommend.assert_called_once_with()


def test_unknown_job_and_missing_viewer(app):
    client = app.test_client()
    assert client.get('/api/job/absent').status_code == 404
    assert client.get('/viewer/old/absent').status_code == 404
    assert client.get('/api/state').get_json() == {'jobs': [], 'worker_broken': False, 'worker_error': ''}


def legacy_artifacts(app, srcname='sample'):
    manager = app.extensions['seethrough_jobs']
    folder = manager.runs_dir/'old-job'/'out'
    for stage in ('stage1_layers', 'stage2_depths', 'stage3_parts'):
        (folder/stage/srcname).mkdir(parents=True)
    dangerous = '</script><script>alert("x")</script>'
    (folder/'stage1_layers'/srcname/'manifest.json').write_text(json.dumps([
        {'i': 0, 'tag': dangerous, 'file': '00_layer.png'}]), encoding='utf-8')
    (folder/'stage2_depths'/srcname/'manifest.json').write_text(json.dumps([
        {'i': 0, 'tag': 'depth', 'file': '00_depth.png'}]), encoding='utf-8')
    (folder/'stage3_parts'/srcname/'manifest.json').write_text(json.dumps([
        {'i': 0, 'tag': 'back', 'file': '00_back.png', 'dfile': '00_depth.png', 'median': 1.0, 'xyxy': [0,0,2,2]},
        {'i': 1, 'tag': 'front', 'file': '01_front.png', 'dfile': '01_depth.png', 'median': 0.0, 'xyxy': [0,0,2,2]},
    ]), encoding='utf-8')
    return folder


def test_old_task_viewer_uses_escaped_json_and_works_without_job_state(app):
    folder = legacy_artifacts(app, "sample's")
    client = app.test_client()
    response = client.get("/viewer/old-job/sample's")
    html = response.get_data(as_text=True)
    assert response.status_code == 200
    assert 'sample&#39;s · 图层查看器' in html
    assert '<script>alert(' not in html
    assert '\\u003c/script\\u003e' in html
    start = html.index('<script id="viewer-data" type="application/json">')
    data = json.loads(html[start:].split('>', 1)[1].split('</script>', 1)[0])
    assert len(data['layers']) == 1 and len(data['depths']) == 1 and len(data['parts']) == 2
    assert data['parts'][0]['durl']
    assert data['full']['url'].startswith('/runs/old-job/out/stage1_')
    assert not app.extensions['seethrough_jobs'].jobs
    path = folder/'readme.txt'
    path.write_text('old output', encoding='utf-8')
    assert client.get('/runs/old-job/out/readme.txt').data == b'old output'


def test_viewer_page_moves_visibility_toolbar_into_left_column(app):
    legacy_artifacts(app)
    html = app.test_client().get('/viewer/old-job/sample').get_data(as_text=True)
    header = html.split('</header>')[0]
    assert 'id="showall"' not in header and 'id="hideall"' not in header
    aside = html.split('<aside>', 1)[1].split('</aside>')[0]
    assert 'class="list-tools"' in aside
    assert aside.index('list-tools') < aside.index('id="list"')
    assert 'id="showall"' in aside and 'id="hideall"' in aside
    assert '拖拽' in html and '导出调整后 PSD' in header


def test_index_page_offers_task_card_fold_button(app):
    js = app.test_client().get('/static/index.js').get_data(as_text=True)
    assert 'class="fold"' in js and 'stf_folded_v1' in js
    css = app.test_client().get('/static/index.css').get_data(as_text=True)
    assert '.card.collapsed' in css


def test_index_page_split_flags_in_main_panel_and_resolution_options(app):
    html = app.test_client().get('/').get_data(as_text=True)
    main, details = html.split('<details>', 1)
    assert 'id="lr_split"' in main and 'id="hair_split"' in main
    assert 'tblr_split' not in details
    for value in ('768', '1024', '1280', '1536', '2048'):
        assert f'<option value="{value}"' in html
    assert '<option value="1536" selected>' in html
    assert 'value="896"' not in html and 'value="2560"' not in html
    assert 'id="res_up"' in html and 'id="res_down"' in html
    js = app.test_client().get('/static/index.js').get_data(as_text=True)
    assert 'RES_STEP=128' in js and 'res_up' in js


def test_export_upscaler_options_gate_on_weights(app, monkeypatch):
    # 提交表单不再含导出画布/超分;超分是主页项目行的独立按钮(画布/模型下拉),
    # 查看器不再有按需导出面板;权重可用性由导出 API 服务端兜底
    folder = legacy_artifacts(app)
    manager = app.extensions['seethrough_jobs']
    manager.jobs['old-job'] = {'id': 'old-job', 'status': 'done', 'results': [], 'log': [],
                               'dir': str(folder.parent)}
    (folder/'stage3_parts'/'sample'/'frame.json').write_text('[1280, 1280]', encoding='utf-8')
    monkeypatch.setattr('seethrough.sr_weights.cugan_available', lambda: False)
    monkeypatch.setattr('seethrough.sr_weights.seedvr2_available', lambda: False)
    client = app.test_client()
    main = client.get('/').get_data(as_text=True)
    assert 'id="export_size"' not in main and 'id="upscaler"' not in main
    js = client.get('/static/index.js').get_data(as_text=True)
    assert 'data-role="size"' in js and 'data-role="sr"' in js, '主页项目行保留画布/超分下拉'
    assert 'data-export' in js and 'data-download' in js, '超分与下载按钮分离'
    vjs = client.get('/static/viewer.js').get_data(as_text=True)
    assert 'EXPORT.upscales' not in vjs, '查看器不再有按需导出面板'
    response = client.post('/api/job/old-job/export',
                           json={'src': 'sample', 'export_size': 2048, 'upscaler': 'cugan'})
    assert response.status_code == 400 and 'CUGAN' in response.get_json()['error']
    monkeypatch.setattr('seethrough.sr_weights.seedvr2_available', lambda: True)
    response = client.post('/api/job/old-job/export',
                           json={'src': 'sample', 'export_size': 2048, 'upscaler': 'seedvr2'})
    assert response.status_code == 200, response.get_data(as_text=True)
    export_id = response.get_json()['id']
    assert manager.jobs[export_id]['kind'] == 'export' and manager.jobs[export_id]['status'] == 'queued'


def test_export_run_backfills_parent_sr_and_links_sr_viewer(app):
    '''重采样导出完成:Lanczos 放大(无模型)→ 部件集落盘 + 父任务 sr 摘要回填 +
    导出任务结果挂 SR 部件查看器;SR 部件集可经 parts_only 回退直接打开。'''
    import numpy as np
    from PIL import Image
    folder = legacy_artifacts(app)
    manager = app.extensions['seethrough_jobs']
    parts = folder/'stage3_parts'/'sample'
    (parts/'frame.json').write_text('[8, 8]', encoding='utf-8')
    for i, (fname, dname) in enumerate((('00_back.png', '00_depth.png'),
                                        ('01_front.png', '01_depth.png'))):
        img = np.zeros((2, 2, 4), np.uint8)
        img[..., :3] = 120 + 60 * i
        img[..., 3] = 255
        Image.fromarray(img, 'RGBA').save(parts/fname)
        Image.fromarray(np.full((2, 2), 50 * i, np.uint8), 'L').save(parts/dname)
    manager.jobs['old-job'] = {'id': 'old-job', 'status': 'done', 'results': [],
                               'log': [], 'dir': str(folder.parent)}
    exp = manager.new_export_job(manager.jobs['old-job'], 'sample', 64, 'off')
    manager.jobs[exp['id']] = exp
    manager._run_export(exp)
    assert exp['status'] == 'done', exp.get('error')
    # 父任务回填:下载按钮与对比条的数据源
    sr = manager.jobs['old-job']['sr']['sample']
    assert sr['size'] == 64 and sr['upscaler'] == 'off' and sr['label'] == 'Lanczos4'
    assert sr['parts'] == 'sample__64'
    assert sr['psd'] == '/runs/old-job/out/sample_64.psd'
    assert sr['viewer'] == '/viewer/old-job/sample__64#parts'
    assert sr['preview'] == '/runs/old-job/out/preview_sample_64.png'
    assert any('超分完成' in line for line in manager.jobs['old-job']['log'])
    assert any('开始超分' in line for line in manager.jobs['old-job']['log'])
    # 导出任务自身结果:挂 SR 部件查看器链接
    item = next(r for r in exp['results'] if r.get('psd'))
    assert item['viewer'] == '/viewer/old-job/sample__64#parts'
    assert item['vlabel'] == 'SR 部件查看器'
    # 部件集落盘且带 frame.json(支持链式再导出)
    sr_parts = folder/'stage3_parts'/'sample__64'
    assert (sr_parts/'manifest.json').is_file() and (sr_parts/'frame.json').is_file()
    # SR 部件集查看器:parts_only 回退,layers 即部件清单,无阶段1图层选项
    html = app.test_client().get('/viewer/old-job/sample__64').get_data(as_text=True)
    start = html.index('<script id="viewer-data" type="application/json">')
    data = json.loads(html[start:].split('>', 1)[1].split('</script>', 1)[0])
    assert data['parts_only'] is True
    assert [p['tag'] for p in data['layers']] == ['back', 'front']
    assert '<option value="L"' not in html


def test_viewer_missing_all_manifests_404(app):
    manager = app.extensions['seethrough_jobs']
    manager.jobs['ghost'] = {'id': 'ghost', 'status': 'done', 'results': [],
                             'log': [], 'dir': str(manager.runs_dir/'ghost')}
    assert app.test_client().get('/viewer/ghost/nothing').status_code == 404


def test_export_part_progress_updates_and_worker_log_goes_to_parent(app, monkeypatch):
    '''超分(第四阶段)进度:部件 i/n 映射为真实进度(非按次数饱和);
    SeedVR2 子进程日志行经 log_cb 写入父任务日志(带 [seedvr2] 前缀)。'''
    import numpy as np
    from PIL import Image
    folder = legacy_artifacts(app)
    manager = app.extensions['seethrough_jobs']
    parts = folder/'stage3_parts'/'sample'
    (parts/'frame.json').write_text('[8, 8]', encoding='utf-8')
    for i, (fname, dname) in enumerate((('00_back.png', '00_depth.png'),
                                        ('01_front.png', '01_depth.png'))):
        img = np.zeros((2, 2, 4), np.uint8)
        img[..., :3] = 120 + 60 * i
        img[..., 3] = 255
        Image.fromarray(img, 'RGBA').save(parts/fname)
        Image.fromarray(np.full((2, 2), 50 * i, np.uint8), 'L').save(parts/dname)
    manager.jobs['old-job'] = {'id': 'old-job', 'status': 'done', 'results': [],
                               'log': [], 'dir': str(folder.parent)}

    def fake_load(upscaler, model_dir=None, log_cb=None):
        assert upscaler == 'seedvr2'
        if log_cb is not None:
            log_cb('Loading model_weight: 3b_fp8')
            log_cb('fake ready')
        return (lambda ext, size: np.full((size[0], size[1], 3), 0.5, np.float32)), \
            None, 'SeedVR2-3B'

    monkeypatch.setattr('seethrough.sr_common.load_export_upscaler', fake_load)
    updates = []
    original_update = manager._update
    monkeypatch.setattr(manager, '_update',
                        lambda job, **kw: (updates.append(kw), original_update(job, **kw)) and None)
    exp = manager.new_export_job(manager.jobs['old-job'], 'sample', 64, 'seedvr2')
    manager.jobs[exp['id']] = exp
    manager._run_export(exp)
    assert exp['status'] == 'done', exp.get('error')
    # 部件进度:两个部件(均有 alpha)各一条,进度按 i/n 递增而非按次数饱和
    part_updates = [u for u in updates if str(u.get('stage', '')).startswith('超分 · 部件 ')]
    assert [u['stage'] for u in part_updates] == ['超分 · 部件 1/2', '超分 · 部件 2/2']
    assert part_updates[0]['progress'] < part_updates[1]['progress'] <= 85
    # 子进程日志行写入父任务日志
    parent_log = manager.jobs['old-job']['log']
    assert any('[seedvr2] Loading model_weight: 3b_fp8' in line for line in parent_log)
    assert any('[seedvr2] fake ready' in line for line in parent_log)
    # /api/job 的 log_lines 参数(复制日志按钮取完整日志)
    client = app.test_client()
    data = client.get('/api/job/old-job?log_lines=2').get_json()
    assert len(data['log_tail']) == 2
    data = client.get('/api/job/old-job?log_lines=0').get_json()   # 越界下限收敛到 1
    assert len(data['log_tail']) == 1
    data = client.get('/api/job/old-job?log_lines=abc').get_json()  # 非法回退默认 60
    assert len(data['log_tail']) == len(parent_log)
    data = client.get('/api/job/old-job').get_json()
    assert data['log_tail'] == list(parent_log)[-60:]


def test_export_error_logs_to_parent(app):
    '''超分(第四阶段)失败:导出任务转 error,失败信息写入父任务日志
    (导出任务本身不在 WebUI 列表显示,父任务卡经 srJobs 展示错误)'''
    folder = legacy_artifacts(app)
    manager = app.extensions['seethrough_jobs']
    (folder/'stage3_parts'/'sample'/'frame.json').write_text('[8, 8]', encoding='utf-8')
    # 清单引用的部件 PNG 未落盘:load_parts 报错
    manager.jobs['old-job'] = {'id': 'old-job', 'status': 'done', 'results': [],
                               'log': [], 'dir': str(folder.parent)}
    exp = manager.new_export_job(manager.jobs['old-job'], 'sample', 64, 'off')
    manager.jobs[exp['id']] = exp
    manager._run_export(exp)
    assert exp['status'] == 'error' and exp['error']
    assert any('超分失败' in line for line in manager.jobs['old-job']['log'])
    assert 'sr' not in manager.jobs['old-job'], '失败不回填 sr'


def test_viewer_nosr_manifest_exposed_for_sr_compare(app):
    legacy_artifacts(app)
    folder = app.extensions['seethrough_jobs'].runs_dir/'old-job'/'out'
    nosr = folder/'stage3_parts_nosr'/'sample'
    nosr.mkdir(parents=True)
    (nosr/'manifest.json').write_text(json.dumps([
        {'i': 0, 'tag': 'back', 'file': '00_back.png', 'median': 1.0, 'xyxy': [0, 0, 2, 2]}]), encoding='utf-8')
    client = app.test_client()
    html = client.get('/viewer/old-job/sample').get_data(as_text=True)
    start = html.index('<script id="viewer-data" type="application/json">')
    data = json.loads(html[start:].split('>', 1)[1].split('</script>', 1)[0])
    assert len(data['nosr']) == 1
    assert data['nosr'][0]['url'].endswith('/stage3_parts_nosr/sample/00_back.png')
    assert '<option value="sr">' in html
    # 旧任务(无 nosr 产物): 空列表且不渲染 SR 选项
    legacy_artifacts(app, 'plain')
    html2 = client.get('/viewer/old-job/plain').get_data(as_text=True)
    start = html2.index('<script id="viewer-data" type="application/json">')
    data2 = json.loads(html2[start:].split('>', 1)[1].split('</script>', 1)[0])
    assert data2['nosr'] == []
    assert '<option value="sr">' not in html2


def test_viewer_frontend_contract_passes_in_node():
    node = shutil.which('node')
    if not node:
        pytest.skip('Node.js is required to exercise the viewer frontend contract')
    script = Path(__file__).with_name('test_viewer_frontend.cjs')
    completed = subprocess.run([node, '--test', str(script)], capture_output=True,
                               text=True, encoding='utf-8', timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_artifact_download_rejects_parent_traversal(app, tmp_path):
    folder = legacy_artifacts(app)
    secret = app.extensions['seethrough_jobs'].runs_dir/'secret.txt'
    secret.write_text('private', encoding='utf-8')
    client = app.test_client()
    assert client.get('/runs/old-job/../secret.txt').status_code == 404
    assert client.get('/runs/../secret.txt').status_code == 404
    assert client.get('/runs/old-job/out/../../../secret.txt').status_code == 404


@pytest.mark.parametrize('order', [None, [0], [0,0], [True,0], [1,'0'], [2,0], 'bad'])
def test_reorder_validates_complete_integer_permutation(app, order):
    legacy_artifacts(app)
    response = app.test_client().post('/viewer/old-job/sample/reorder', json={'order': order})
    assert response.status_code == 400


@pytest.mark.parametrize('canvas', [(6, 4), (4, 6), (4, 4)])
def test_reorder_preserves_psd_preview_and_order_contract(app, canvas):
    from PIL import Image
    from psd_tools import PSDImage
    folder = legacy_artifacts(app)
    part_dir = folder/'stage3_parts'/'sample'
    Image.new('RGBA',(2,2),(255,0,0,255)).save(part_dir/'00_back.png')
    Image.new('RGBA',(2,2),(0,255,0,255)).save(part_dir/'01_front.png')
    PSDImage.new('RGBA', canvas).save(folder/'sample.psd')
    client = app.test_client()
    response = client.post('/viewer/old-job/sample/reorder', json={'order':[1,0]})
    assert response.status_code == 200, response.get_data(as_text=True)
    result = response.get_json()
    assert set(result) == {'psd','preview','order'}
    assert result['order'] == ['front','back']
    assert client.get(result['psd']).status_code == 200
    assert client.get(result['preview']).status_code == 200
    psd = PSDImage.open(folder/'stage3_sample_adjusted.psd')
    assert psd.size == canvas and [layer.name for layer in psd] == ['front','back']
    with Image.open(io.BytesIO(client.get(result['preview']).data)) as preview:
        assert preview.size == canvas
        assert preview.getpixel((0, 0)) == (255, 0, 0, 255)


def _part_fixtures(app, with_depths=True):
    from PIL import Image
    from psd_tools import PSDImage
    folder = legacy_artifacts(app)
    part_dir = folder/'stage3_parts'/'sample'
    Image.new('RGBA',(2,2),(255,0,0,255)).save(part_dir/'00_back.png')
    Image.new('RGBA',(2,2),(0,255,0,255)).save(part_dir/'01_front.png')
    if with_depths:
        Image.new('L',(2,2),60).save(part_dir/'00_depth.png')
        Image.new('L',(2,2),120).save(part_dir/'01_depth.png')
    PSDImage.new('RGBA',(6,4)).save(folder/'sample.psd')
    PSDImage.new('L',(6,4)).save(folder/'sample_depth.psd')
    (folder/'sample.psd.json').write_text(json.dumps({
        'parts':{'back':{'xyxy':[0,0,2,2],'depth_median':1.0},
                 'front':{'xyxy':[0,0,2,2],'depth_median':0.0}},
        'frame_size':[4,6]}), encoding='utf-8')
    (folder/'stage3_sample_zorder.txt').write_text('# stale\n', encoding='utf-8')
    return folder


def test_reorder_save_writes_z_order_back_into_original_project(app):
    from psd_tools import PSDImage
    folder = _part_fixtures(app)
    response = app.test_client().post('/viewer/old-job/sample/reorder',
                                      json={'order':[1,0], 'save':True})
    assert response.status_code == 200, response.get_data(as_text=True)
    result = response.get_json()
    assert set(result) == {'saved','depth_psd','order','psd'}
    assert result['saved'] is True and result['depth_psd'] is True
    assert result['order'] == ['front','back']
    assert result['psd'] == '/runs/old-job/out/sample.psd'
    # 主 PSD 与深度 PSD: 顺序翻转, 表示保持裁剪层原样
    psd = PSDImage.open(folder/'sample.psd')
    assert psd.size == (6,4) and [layer.name for layer in psd] == ['front','back']
    assert [layer.name for layer in PSDImage.open(folder/'sample_depth.psd')] == ['front','back']
    # manifest 重排并重新编号
    manifest = json.loads((folder/'stage3_parts'/'sample'/'manifest.json').read_text(encoding='utf-8'))
    assert [(m['i'],m['tag'],m['file']) for m in manifest] == \
        [(0,'front','01_front.png'),(1,'back','00_back.png')]
    # zorder 清单与 .psd.json 同步
    zlines = (folder/'stage3_sample_zorder.txt').read_text(encoding='utf-8').splitlines()
    assert '00  front' in zlines[2] and '01  back' in zlines[3]
    meta = json.loads((folder/'sample.psd.json').read_text(encoding='utf-8'))
    assert list(meta['parts']) == ['front','back'] and meta['frame_size'] == [4,6]
    # 不触碰一次性 adjusted 导出
    assert not (folder/'stage3_sample_adjusted.psd').exists()


def test_repeat_save_and_export_use_stable_files_without_duplicate_results(app):
    from psd_tools import PSDImage
    folder = _part_fixtures(app)
    manager = app.extensions['seethrough_jobs']
    preview = {'name': 'stage 1', 'viewer': '/viewer/old-job/sample'}
    previous = {'name': 'sample', 'psd': '/runs/old-job/out/sample.psd', 'preview': 'old'}
    job = {'id': 'old-job', 'dir': str(folder.parent), 'results': [preview, previous]}
    manager.add_job(job)
    body = {'order': [1, 0], 'order_files': ['01_front.png', '00_back.png']}
    client = app.test_client()
    for save in (True, True, False):
        res = client.post('/viewer/old-job/sample/reorder', json={**body, 'save': save})
        assert res.status_code == 200, res.get_data(as_text=True)
        assert res.get_json()['order'] == ['front', 'back']
        psd = PSDImage.open(folder / Path(res.get_json()['psd']).name)
        assert [layer.name for layer in psd] == ['front', 'back']
        assert len(job['results']) == 2 and job['results'][0] == preview


@pytest.mark.parametrize('invalid', [{'save': 'false'}, {'order_files': ['bad', 'bad']}])
def test_invalid_reorder_preserves_original(app, invalid):
    folder = _part_fixtures(app)
    main = folder / 'sample.psd'
    before = main.read_bytes()
    res = app.test_client().post('/viewer/old-job/sample/reorder',
                                 json={'save': True, 'order': [1, 0], **invalid})
    assert res.status_code == 400 and main.read_bytes() == before


def test_invalid_sidecar_preserves_original_outputs(app):
    folder = _part_fixtures(app)
    sidecar = folder / 'sample.psd.json'
    sidecar.write_text('incomplete', encoding='utf-8')
    before = {p: p.read_bytes() for p in folder.rglob('*') if p.is_file()}
    res = app.test_client().post('/viewer/old-job/sample/reorder', json={'order': [1, 0], 'save': True})
    assert res.status_code == 400
    assert all(p.read_bytes() == original for p, original in before.items())


def test_reorder_rejects_excess_work_before_writing(app, monkeypatch):
    from seethrough.web import reorder
    folder = _part_fixtures(app)
    monkeypatch.setattr(reorder, 'MAX_LAYER_PIXELS', 30)  # two padded 6×4 layers
    res = app.test_client().post('/viewer/old-job/sample/reorder', json={'order': [1, 0]})
    assert res.status_code == 400
    assert not (folder / 'stage3_sample_adjusted.psd').exists()


def test_reorder_save_skips_depth_psd_when_depths_are_missing(app):
    from psd_tools import PSDImage
    folder = _part_fixtures(app, with_depths=False)
    response = app.test_client().post('/viewer/old-job/sample/reorder',
                                      json={'order':[1,0], 'save':True})
    assert response.status_code == 200, response.get_data(as_text=True)
    result = response.get_json()
    assert result['depth_psd'] is False
    assert [layer.name for layer in PSDImage.open(folder/'sample.psd')] == ['front','back']
    manifest = json.loads((folder/'stage3_parts'/'sample'/'manifest.json').read_text(encoding='utf-8'))
    assert [(m['i'],m['tag']) for m in manifest] == [(0,'front'),(1,'back')]


def make_job_folder(app, with_meta=True):
    from psd_tools import PSDImage
    root = app.extensions['seethrough_jobs'].runs_dir/'old-job'
    (root/'in').mkdir(parents=True)
    (root/'out').mkdir(parents=True)
    (root/'in'/'sample.png').write_bytes(b'input-bytes')
    PSDImage.new('RGBA',(6,4)).save(root/'out'/'sample.psd')
    if with_meta:
        (root/'project.json').write_text(json.dumps({
            'format':'see-through-project','version':1,'id':'old-job','created':100.0,
            'files':['sample.png'],'cfg':{'resolution':1536}}), encoding='utf-8')
    return root


def test_project_export_returns_zip_with_metadata_and_artifacts(app):
    import zipfile
    make_job_folder(app)
    response = app.test_client().get('/api/project/old-job')
    assert response.status_code == 200
    assert 'see-through-old-job.stpx' in response.headers.get('Content-Disposition','')
    with zipfile.ZipFile(io.BytesIO(response.data)) as zf:
        names = set(zf.namelist())
        assert {'project.json','in/sample.png','out/sample.psd'} <= names
        assert zf.read('in/sample.png') == b'input-bytes'
        assert json.loads(zf.read('project.json'))['version'] == 1


def test_project_export_synthesizes_metadata_for_legacy_folder(app):
    import zipfile
    make_job_folder(app, with_meta=False)
    response = app.test_client().get('/api/project/old-job')
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.data)) as zf:
        meta = json.loads(zf.read('project.json'))
        assert meta['format'] == 'see-through-project'
        assert meta['files'] == ['sample.png'] and meta['cfg'] == {}


def test_project_export_unknown_job(app):
    assert app.test_client().get('/api/project/missing').status_code == 404


def build_project_zip(with_psd=False):
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,'w') as zf:
        zf.writestr('project.json', json.dumps({
            'format':'see-through-project','version':1,'id':'orig-1','created':1.0,
            'files':['a.png'],'cfg':{'resolution':1536},'t0':100.0,'t1':200.0}))
        zf.writestr('in/a.png', b'pixels')
        if with_psd:
            from psd_tools import PSDImage
            psd_buf = io.BytesIO()
            PSDImage.new('RGBA',(8,8)).save(psd_buf)
            zf.writestr('out/a.psd', psd_buf.getvalue())
    return buf.getvalue()


def test_project_import_registers_done_job_and_round_trips(app):
    import zipfile
    payload = build_project_zip(with_psd=True)
    response = app.test_client().post('/api/import',
                                      data={'project':(io.BytesIO(payload),'proj.stpx','application/zip')},
                                      content_type='multipart/form-data')
    assert response.status_code == 200, response.get_data(as_text=True)
    jid = response.get_json()['id']
    assert jid != 'orig-1'
    state = app.test_client().get('/api/state').get_json()
    job = [j for j in state['jobs'] if j['id'] == jid]
    assert len(job) == 1
    assert job[0]['status'] == 'done' and job[0]['files'] == ['a.png']
    assert job[0]['cfg']['resolution'] == 1536 and job[0]['stage'] == '已导入'
    assert job[0]['results'] and 'psd' in job[0]['results'][0]
    target = app.extensions['seethrough_jobs'].runs_dir/jid
    assert (target/'in'/'a.png').read_bytes() == b'pixels'
    meta = json.loads((target/'project.json').read_text(encoding='utf-8'))
    assert meta['id'] == jid and meta['original_id'] == 'orig-1'
    repack = app.test_client().get(f'/api/project/{jid}')
    assert repack.status_code == 200
    with zipfile.ZipFile(io.BytesIO(repack.data)) as zf:
        assert 'in/a.png' in zf.namelist() and 'out/a.psd' in zf.namelist()


def make_bad_zip(kind):
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,'w') as zf:
        if kind == 'no-meta':
            zf.writestr('in/a.png', b'x')
        elif kind == 'slip':
            zf.writestr('project.json', '{}')
            zf.writestr('../evil.txt', b'x')
        elif kind == 'bad-meta':
            zf.writestr('project.json',
                        json.dumps({'format':'nope','version':1,'files':['a.png'],'cfg':{}}))
        elif kind == 'bad-version':
            zf.writestr('project.json',
                        json.dumps({'format':'see-through-project','version':9,
                                    'files':['a.png'],'cfg':{}}))
    return buf.getvalue()


@pytest.mark.parametrize('kind', ['no-meta','slip','bad-meta','bad-version','corrupt'])
def test_project_import_rejects_invalid_payloads(app, kind):
    payload = b'not-a-zip' if kind == 'corrupt' else make_bad_zip(kind)
    response = app.test_client().post('/api/import',
                                      data={'project':(io.BytesIO(payload),'bad.stpx','application/zip')},
                                      content_type='multipart/form-data')
    assert response.status_code == 400
    manager = app.extensions['seethrough_jobs']
    if manager.runs_dir.exists():
        assert not list(manager.runs_dir.rglob('evil.txt')), 'zip-slip 成员不得落盘'


def test_project_import_rejects_wrong_extension_or_missing_field(app):
    response = app.test_client().post('/api/import',
                                      data={'project':(io.BytesIO(b'x'),'notes.txt','text/plain')},
                                      content_type='multipart/form-data')
    assert response.status_code == 400
    assert app.test_client().post('/api/import', content_type='multipart/form-data').status_code == 400


def test_pages_expose_project_controls(app):
    legacy_artifacts(app)
    client = app.test_client()
    index_html = client.get('/').get_data(as_text=True)
    assert 'id="importbtn"' in index_html and 'id="import-input"' in index_html
    assert 'id="examples-row"' in index_html and 'id="clear-sel"' in index_html
    assert 'id="env"' in index_html
    viewer_html = client.get('/viewer/old-job/sample').get_data(as_text=True)
    assert 'id="saveorder"' in viewer_html
    index_js = client.get('/static/index.js').get_data(as_text=True)
    assert '/api/import' in index_js and '/api/project/' in index_js
    assert '/examples/' in index_js and 'indexedDB' in index_js
    assert '/api/env' in index_js


def test_api_env_reports_python_cuda_and_model_state(app, tmp_path, monkeypatch):
    from seethrough import model_store as ms
    fake = {
        'seethroughv0.0.2_layerdiff3d_nf4': {'model_index.json': 4, 'unet.safetensors': 7},
        'seethroughv0.0.1_marigold_nf4': {'model_index.json': 4, 'model.safetensors': 7},
    }
    monkeypatch.setattr(ms, '_REPO_MANIFESTS', fake)
    model_root = tmp_path / 'models'
    for name, files in fake.items():
        for rel, size in files.items():
            p = model_root / name / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b'w' * size)
    monkeypatch.setenv('SEETHROUGH_MODEL_DIR', str(model_root))
    monkeypatch.delenv('SEETHROUGH_MODEL_SOURCE', raising=False)
    data = app.test_client().get('/api/env').get_json()
    assert data['python']['version'] and data['python']['executable']
    assert isinstance(data['cuda'], dict) and 'available' in data['cuda']
    model = data['model']
    assert set(model['repos']) == {'seethroughv0.0.2_layerdiff3d', 'seethroughv0.0.1_marigold',
                                   'seethroughv0.0.2_layerdiff3d_nf4', 'seethroughv0.0.1_marigold_nf4'}
    assert model['nf4_ready'] is True and model['bf16_ready'] is False
    assert model['recommended_nf4'] is True  # REC fixture: nf4
    assert model['source'] == 'auto'
    assert model['dir'] == str(model_root)
    # 超分权重可用性(项目行导出控件用):模型根下无 realcugan/seedvr2 → 均不可用
    assert data['sr'] == {'cugan': False, 'seedvr2': False}


def test_api_env_reports_missing_model_repos(app, tmp_path, monkeypatch):
    monkeypatch.setenv('SEETHROUGH_MODEL_DIR', str(tmp_path / 'empty'))
    model = app.test_client().get('/api/env').get_json()['model']
    assert model['nf4_ready'] is False and model['bf16_ready'] is False
    assert all(v is False for v in model['repos'].values())


def test_api_env_seedvr2_requires_extra_deps(app, tmp_path, monkeypatch):
    '''SeedVR2 可用性 = 权重 AND 增量运行依赖(缺依赖时 UI 禁用)。'''
    monkeypatch.setenv('SEETHROUGH_MODEL_DIR', str(tmp_path / 'empty'))
    from seethrough.web import routes as web_routes

    monkeypatch.setattr('seethrough.sr_weights.seedvr2_available', lambda: True)
    monkeypatch.setattr(web_routes, '_sr_extra_deps_ready', lambda: False)
    assert web_routes._sr_extra_deps_ready() is False
    data = app.test_client().get('/api/env').get_json()
    assert data['sr']['seedvr2'] is False, '权重齐但缺运行依赖:仍不可用'
    monkeypatch.setattr(web_routes, '_sr_extra_deps_ready', lambda: True)
    data = app.test_client().get('/api/env').get_json()
    assert data['sr']['seedvr2'] is True, '权重 + 依赖齐:可用'


def test_examples_route_serves_repo_examples_and_rejects_traversal(app, tmp_path):
    (tmp_path/'examples').mkdir()
    (tmp_path/'examples'/'sample.png').write_bytes(b'example-bytes')
    client = app.test_client()
    response = client.get('/examples/sample.png')
    assert response.status_code == 200 and response.data == b'example-bytes'
    assert client.get('/examples/missing.png').status_code == 404
    assert client.get('/examples/../secret.txt').status_code == 404
    assert client.get('/examples/sub/../../secret.txt').status_code == 404


@pytest.mark.parametrize('fail', [False, True])
def test_main_owns_worker_lifecycle_without_starting_real_server(app, monkeypatch, fail):
    from seethrough.web.app import main
    from seethrough.runtime import bootstrap
    calls = []
    manager = app.extensions['seethrough_jobs']
    monkeypatch.setattr(bootstrap, 'configure_allocator', lambda: calls.append('allocator'))
    monkeypatch.setattr(manager, 'start', lambda: calls.append('start'))
    monkeypatch.setattr(manager, 'close', lambda: calls.append('close'))
    def server(**kwargs):
        calls.append('server')
        assert kwargs == dict(host='127.0.0.2', port=9876, threaded=True, debug=False, use_reloader=False)
        if fail:
            raise RuntimeError('server failed')
    monkeypatch.setattr(app, 'run', server)
    if fail:
        with pytest.raises(RuntimeError, match='server failed'):
            main(['--host', '127.0.0.2', '--port', '9876'], application=app)
    else:
        main(['--host', '127.0.0.2', '--port', '9876'], application=app)
    assert calls == ['allocator', 'start', 'server', 'close']


def test_upload_unicode_name_and_duplicate_validation(app):
    client = app.test_client()
    response = client.post('/api/submit', data={'files': (io.BytesIO(b'image'), '/fakepath/角色.png')})
    assert response.status_code == 200
    job = app.extensions['seethrough_jobs'].jobs[response.get_json()['id']]
    assert job['files'] == ['角色.png']
    assert (Path(job['dir'])/'in'/'角色.png').read_bytes() == b'image'
    response = client.post('/api/submit', data={'files': [(io.BytesIO(b'a'),'same.png'),(io.BytesIO(b'b'),'same.png')]})
    assert response.status_code == 400


@pytest.mark.parametrize('host,browser_host', [('127.0.0.1', '127.0.0.1'),
                                               ('0.0.0.0', '127.0.0.1'), ('::', '[::1]')])
@pytest.mark.parametrize('fail', [False, True])
def test_browser_opens_only_after_successful_bind(app, monkeypatch, host, browser_host, fail):
    import threading
    import webbrowser
    from types import SimpleNamespace
    from werkzeug import serving
    from seethrough.web.app import main
    from seethrough.runtime import bootstrap
    calls = []
    manager = app.extensions['seethrough_jobs']
    monkeypatch.setattr(bootstrap, 'configure_allocator', lambda: None)
    monkeypatch.setattr(manager, 'start', lambda: calls.append('worker start'))
    monkeypatch.setattr(manager, 'close', lambda: calls.append('worker close'))
    monkeypatch.setattr(webbrowser, 'open', lambda url: calls.append(url) or True)

    class Server:
        server_port = 9000
        def __enter__(self): return self
        def __exit__(self, *args): calls.append('server close')
        def serve_forever(self): calls.append('serve')

    def make_server(bind_host, port, application, *, threaded):
        assert (bind_host, port, application, threaded) == (host, 9000, app, True)
        calls.append('bind')
        if fail:
            raise OSError('port already occupied')
        return Server()

    def thread(*, target, args, daemon):
        assert daemon is True
        return SimpleNamespace(start=lambda: target(*args))

    monkeypatch.setattr(serving, 'make_server', make_server)
    monkeypatch.setattr(threading, 'Thread', thread)
    argv = ['--open-browser', '--host', host, '--port', '9000']
    if fail:
        with pytest.raises(OSError, match='port already occupied'):
            main(argv, application=app)
        assert calls == ['worker start', 'bind', 'worker close']
    else:
        main(argv, application=app)
        assert calls == ['worker start', 'bind', f'http://{browser_host}:9000',
                         'serve', 'server close', 'worker close']


def test_warm_runtime_caches_recommendation(app, monkeypatch):
    from seethrough.runtime import hardware
    from seethrough.web.app import _warm_runtime
    monkeypatch.setattr(hardware, 'recommend_config', lambda: {'nf4': True, 'vram_gb': 16, 'resolution': 1280})
    monkeypatch.setattr(hardware, 'nf4_supported', lambda: False)
    _warm_runtime(app)
    assert app.config['RECOMMENDATION']['nf4'] is False
    assert app.config['RECOMMENDATION']['vram_gb'] == 16


def test_main_skips_warmup_under_testing(app, monkeypatch):
    from seethrough.web.app import main
    calls = []
    monkeypatch.setattr('seethrough.web.app._warm_runtime', lambda a: calls.append('warm'))
    manager = app.extensions['seethrough_jobs']
    monkeypatch.setattr(manager, 'start', lambda: None)
    monkeypatch.setattr(manager, 'close', lambda: None)
    monkeypatch.setattr(app, 'run', lambda **kwargs: None)
    main([], application=app)
    assert calls == []   # TESTING 下不起预热线程,请求路径按需计算


def test_cold_start_index_renders_placeholder_and_js_backfill(tmp_path):
    from seethrough.web import create_app
    app = create_app({'project_root': str(tmp_path), 'runs_dir': tmp_path/'runs'})
    html = app.test_client().get('/').get_data(as_text=True)
    assert '检测环境中' in html
    assert '已按显存' not in html
    assert '<option value="1536" selected>' not in html
    assert 'id="nf4" checked' not in html
    from seethrough.web import app as app_module
    static = Path(app_module.__file__).parent/'static'/'index.js'
    assert '/api/recommend' in static.read_text('utf-8')


def test_warm_recommendation_short_circuits_index_placeholder(app, monkeypatch):
    from seethrough.runtime import hardware
    from seethrough.web.app import _warm_runtime
    monkeypatch.setattr(hardware, 'recommend_config', lambda: {'nf4': True, 'vram_gb': 16, 'resolution': 1280, 'export_size': 2048})
    monkeypatch.setattr(hardware, 'nf4_supported', lambda: True)
    _warm_runtime(app)
    html = app.test_client().get('/').get_data(as_text=True)
    assert '<option value="1280" selected>' in html
    assert 'id="nf4" checked' in html
    assert '已按显存 16GB' in html


def test_example_thumbnails_served_from_static(app):
    from pathlib import Path
    static = Path(app.static_folder)
    thumbs = static/'examples_thumbs'
    assert thumbs.is_dir() and any(thumbs.glob('*.jpg'))
    client = app.test_client()
    for name in ('test_image.jpg', 'maid_whale_girl.jpg'):
        result = client.get('/static/examples_thumbs/'+name)
        assert result.status_code == 200 and len(result.data) < 20_000, name
    assert client.get('/static/examples_thumbs/missing.jpg').status_code == 404


def test_index_js_uses_thumbnails_for_examples(app):
    js = app.test_client().get('/static/index.js').get_data(as_text=True)
    assert '/static/examples_thumbs/' in js
    assert "img.src='/examples/'" not in js   # 原图仅在点击时按需加载
