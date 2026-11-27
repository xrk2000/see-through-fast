"""Factory, static resources and legacy artifact routes without a server or GPU."""
import io
import json
import os
from pathlib import Path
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
    assert '<option value="1792"' in html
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
