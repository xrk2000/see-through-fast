"""Project archives are untrusted. Exercise budgets with tiny, ordinary files."""
import io
import json
from pathlib import Path
import zipfile

import pytest

from seethrough.web import create_app, project_archive


@pytest.fixture
def app(tmp_path):
    return create_app({'testing': True, 'project_root': tmp_path})


def archive(members=(), **metadata):
    meta = dict(format='see-through-project', version=1, files=['sample.png'], cfg={})
    meta.update(metadata)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('project.json', json.dumps(meta))
        zf.writestr('in/sample.png', b'sample')
        for name, content in members:
            zf.writestr(name, content)
    stream.seek(0)
    return stream


def submit(app, fixture):
    return app.test_client().post('/api/import', data={'project': (fixture, 'sample.stpx')})


def assert_empty(app):
    jobs = app.extensions['seethrough_jobs']
    assert jobs.snapshot() == []
    assert not jobs.runs_dir.exists() or not list(jobs.runs_dir.iterdir())


@pytest.mark.parametrize(('limit', 'maximum'), [
    ('MAX_UPLOAD_BYTES', 120),
    ('MAX_MEMBERS', 3),  # Includes explicit directory entries.
    ('MAX_DIRECTORY_BYTES', 100),
    ('MAX_TOTAL_BYTES', 180),
    ('MAX_MEMBER_BYTES', 100),
    ('MAX_PROJECT_JSON_BYTES', 20),
    ('MAX_SIDECAR_BYTES', 30),
])
def test_small_project_exceeds_individual_budget(app, monkeypatch, limit, maximum):
    fixture = archive([('out/', ''), ('out/sample.psd.json', json.dumps({'notes': 'sample ' * 18}))])
    monkeypatch.setattr(project_archive, limit, maximum)
    response = submit(app, fixture)
    assert response.status_code == 400 and response.get_json()['error']
    assert_empty(app)


def test_project_respects_application_http_body_limit(app):
    app.config['MAX_CONTENT_LENGTH'] = 64
    response = submit(app, archive())
    assert response.status_code == 413 and response.get_json()['error']
    assert_empty(app)


@pytest.mark.parametrize('name', ['out/notes.html', 'out/icon.svg', 'in/notes.txt'])
def test_project_accepts_only_expected_artifact_types(app, name):
    assert submit(app, archive([(name, 'sample')])).status_code == 400
    assert_empty(app)


def test_import_reuses_existing_previews_and_download_links(app, monkeypatch):
    from PIL import Image
    from psd_tools import PSDImage
    from werkzeug.datastructures import FileStorage

    png = io.BytesIO()
    Image.new('RGBA', (2, 2)).save(png, format='PNG')
    psd = io.BytesIO()
    PSDImage.new('RGBA', (2, 2)).save(psd)
    members = [('out/sample.psd', psd.getvalue()), ('out/sample_depth.psd', psd.getvalue()),
               ('out/sample.psd.json', '{}'), ('out/stage3_parts/sample/manifest.json', '[]'),
               ('out/preview_sample.png', png.getvalue()), ('out/sheet_sample.png', png.getvalue())]

    def unexpected(*args, **kwargs):
        pytest.fail('Import must read only the ZIP stream and existing result filenames')

    monkeypatch.setattr(PSDImage, 'open', unexpected)
    monkeypatch.setattr(FileStorage, 'save', unexpected)
    response = submit(app, archive(members))
    assert response.status_code == 200, response.get_data(as_text=True)
    jid = response.get_json()['id']
    result, = app.extensions['seethrough_jobs'].snapshot(jid)['results']
    root = f'/runs/{jid}/out/'
    assert result == {'name': 'sample', 'psd': root + 'sample.psd', 'depth': root + 'sample_depth.psd',
                      'json': root + 'sample.psd.json', 'viewer': f'/viewer/{jid}/sample#parts',
                      'vlabel': '部件查看器(z 序)', 'layers': 0, 'preview': root + 'preview_sample.png',
                      'sheet': root + 'sheet_sample.png'}
    with app.test_client().get(result['preview']) as preview:
        assert preview.mimetype == 'image/png' and preview.data == png.getvalue()
        assert preview.headers['Content-Disposition'].startswith('inline')
        assert preview.headers['X-Content-Type-Options'] == 'nosniff'
    with app.test_client().get(result['psd']) as download:
        assert download.headers['Content-Disposition'].startswith('attachment')
        assert download.data == psd.getvalue()


def test_legacy_artifact_served_only_as_download(app):
    path = app.extensions['seethrough_jobs'].runs_dir / 'old' / 'out' / 'notes.html'
    path.parent.mkdir(parents=True)
    path.write_text('sample notes', encoding='utf-8')
    with app.test_client().get('/runs/old/out/notes.html') as response:
        assert response.data == b'sample notes'
        assert response.mimetype == 'application/octet-stream'
        assert response.headers['Content-Disposition'].startswith('attachment')
        assert response.headers['X-Content-Type-Options'] == 'nosniff'
        assert 'sandbox' in response.headers['Content-Security-Policy']


def test_project_download_omits_links_to_external_artifacts(app, tmp_path):
    root = app.extensions['seethrough_jobs'].runs_dir / 'old'
    (root / 'in').mkdir(parents=True)
    (root / 'in' / 'sample.png').write_bytes(b'sample')
    external = tmp_path / 'other'
    external.mkdir()
    (external / 'notes.txt').write_text('notes', encoding='utf-8')
    try:
        (root / 'out').symlink_to(external, target_is_directory=True)
        (root / 'in' / 'reference.png').symlink_to(external / 'notes.txt')
    except OSError as error:
        pytest.skip(f'Symbolic links unavailable: {error}')
    with app.test_client().get('/api/project/old') as response:
        assert response.status_code == 200
        with zipfile.ZipFile(io.BytesIO(response.data)) as zf:
            assert set(zf.namelist()) == {'in/sample.png', 'project.json'}
            assert json.loads(zf.read('project.json'))['files'] == ['sample.png']


def test_import_removes_partial_files_on_io_error(app, monkeypatch):
    def fail_after_extraction(jid, outdir):
        assert (Path(outdir).parent / 'in' / 'sample.png').is_file()
        raise OSError('fixture read failed')

    monkeypatch.setattr(project_archive, 'existing_results', fail_after_extraction)
    assert submit(app, archive()).status_code == 400
    assert_empty(app)


def test_import_removes_files_when_queue_closes_during_import(app, monkeypatch):
    jobs = app.extensions['seethrough_jobs']

    def closed(job):
        assert (Path(job['dir']) / 'project.json').is_file()
        raise RuntimeError('queue closed')

    monkeypatch.setattr(jobs, 'add_job', closed)
    assert submit(app, archive()).status_code == 503
    assert_empty(app)
