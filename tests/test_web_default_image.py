"""Default-image contract and real JS multipart uploads; no inference or servers."""
import base64
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from seethrough.web import create_app

REC = {'vram_gb': 16, 'nf4': True, 'resolution': 1536, 'export_size': 2048}


def make_app(tmp_path, **settings):
    return create_app({'testing': True, 'project_root': tmp_path,
                       'recommendation': REC, **settings})


def initial_data(client):
    html = client.get('/').get_data(as_text=True)
    start = '<script id="default-image-data" type="application/json">'
    return json.loads(html.split(start, 1)[1].split('</script>', 1)[0])


@pytest.mark.parametrize('configured', [None, '', 'absent.png', 'folder.png', 'not-image.txt'])
def test_missing_or_unsupported_default_does_not_block_upload(tmp_path, configured):
    (tmp_path / 'folder.png').mkdir()
    (tmp_path / 'not-image.txt').write_text('private', encoding='utf-8')
    app = make_app(tmp_path, default_image=configured)
    client = app.test_client()
    assert client.get('/api/default-image').status_code == 404
    assert initial_data(client) is None
    response = client.post('/api/submit', data={'files': (io.BytesIO(b'upload'), 'manual.png')})
    assert response.status_code == 200
    job = app.extensions['seethrough_jobs'].jobs[response.get_json()['id']]
    assert (Path(job['dir']) / 'in' / 'manual.png').read_bytes() == b'upload'
    assert app.extensions['seethrough_jobs']._worker is None
    assert app.extensions['seethrough_jobs']._engine is None


@pytest.mark.parametrize('absolute', [False, True])
def test_only_configured_file_is_exposed_and_path_query_cannot_override(tmp_path, absolute):
    image = tmp_path / "官方示例 & '名.PNG"
    image.write_bytes(b'configured image')
    other = tmp_path / 'secret.png'
    other.write_bytes(b'private data')
    configured = image if absolute else image.name
    app = make_app(tmp_path, default_image=configured)
    client = app.test_client()
    assert app.config['DEFAULT_IMAGE'] == str(image.resolve())
    data = initial_data(client)
    assert data == {'name': image.name, 'url': '/api/default-image'}
    for url in (data['url'], data['url'] + '?path=' + str(other),
                data['url'] + '?path=../../secret.png'):
        response = client.get(url)
        assert response.status_code == 200
        assert response.data == b'configured image'
        assert response.mimetype == 'image/png'
        response.close()
    assert client.get('/api/default-image/secret.png').status_code == 404
    html = client.get('/').get_data(as_text=True)
    assert str(tmp_path) not in html
    assert '<option value="1536" selected>' in html
    assert 'id="export_size"' not in html and 'id="upscaler"' not in html
    assert 'id="nf4" checked' in html
    assert not app.extensions['seethrough_jobs'].runs_dir.exists()
    image.unlink()
    assert client.get('/api/default-image').status_code == 404
    assert initial_data(client) is None


def test_unconfigured_app_cannot_serve_request_path(tmp_path):
    image = tmp_path / 'secret.png'
    image.write_bytes(b'private')
    client = make_app(tmp_path).test_client()
    assert client.get('/api/default-image', query_string={'path': str(image)}).status_code == 404


def test_initial_filename_is_json_escaped(tmp_path, monkeypatch):
    from seethrough.web import routes
    dangerous = '</script><img src=x onerror=alert(1)>.png'
    monkeypatch.setattr(routes, '_default_image', lambda: SimpleNamespace(name=dangerous))
    client = make_app(tmp_path).test_client()
    html = client.get('/').get_data(as_text=True)
    assert dangerous not in html
    assert '\\u003c/script\\u003e' in html
    assert initial_data(client)['name'] == dangerous


@pytest.mark.parametrize('name', ['photo.PNG', 'photo.jpg', 'photo.JPEG', 'photo.webp'])
def test_supported_image_extensions_are_accepted(tmp_path, name):
    client = make_app(tmp_path).test_client()
    assert client.post('/api/submit', data={'files': (io.BytesIO(b'image'), name)}).status_code == 200


@pytest.mark.parametrize('name', ['photo.png.exe', 'photo.svg', 'photo', 'photo.gif'])
def test_unsupported_extension_rejected_before_job_creation(tmp_path, name):
    app = make_app(tmp_path)
    response = app.test_client().post('/api/submit', data={'files': (io.BytesIO(b'bad'), name)})
    assert response.status_code == 400
    assert not app.extensions['seethrough_jobs'].jobs
    assert not app.extensions['seethrough_jobs'].runs_dir.exists()


def test_frontend_races_and_actual_multipart_bytes_reach_backend(tmp_path):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node.js is required to exercise the frontend File/FormData implementation')
    output = tmp_path / 'multipart.json'
    script = Path(__file__).with_name('test_web_image_selection.cjs')
    env = {**os.environ, 'MULTIPART_OUTPUT': str(output)}
    completed = subprocess.run([node, '--test', str(script)], env=env, cwd=tmp_path,
                               capture_output=True, text=True, encoding='utf-8', timeout=30)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    captures = json.loads(output.read_text(encoding='utf-8'))
    assert len(captures) >= 10
    assert {tuple(capture['expectedFlags'][flag] for flag in ('low_vram', 'vae_on_cpu', 'frame_microbatch'))
            for capture in captures} == {(False, False, False), (True, False, False), (False, True, False),
                                         (True, True, False), (True, False, True), (True, True, True)}
    app = make_app(tmp_path)
    client = app.test_client()
    for capture in captures:
        # These bytes come from the production JS handler's FormData via Node's
        # actual Request serializer, not a reconstructed Python upload dict.
        response = client.post('/api/submit', data=base64.b64decode(capture['body']),
                               content_type=capture['contentType'])
        assert response.status_code == 200, response.get_data(as_text=True)
        job = app.extensions['seethrough_jobs'].jobs[response.get_json()['id']]
        assert job['files'] == [item['name'] for item in capture['expected']]
        assert job['cfg']['resolution'] == 1536
        for name, enabled in capture['expectedFlags'].items():
            assert job['cfg'][name] is enabled
        for item in capture['expected']:
            assert (Path(job['dir']) / 'in' / item['name']).read_bytes() == item['bytes'].encode()
    assert app.extensions['seethrough_jobs']._worker is None
    assert app.extensions['seethrough_jobs']._engine is None
