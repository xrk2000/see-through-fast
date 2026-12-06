"""Behavioral Web task tests using the public factory and a CPU-only fake engine."""
import io
import logging
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest

from seethrough.events import ProgressEvent
from seethrough.web import create_app, JobManager

REPORT = {'peak_allocated_bytes': 3 * 2**30, 'peak_reserved_bytes': 4 * 2**30,
          'stages': [{'stage': 'layerdiff', 'seconds': 1.5}]}


class FakeEngine:
    def __init__(self):
        self.last_memory = None
        self.calls = []
        self.generators = []
        self.closed_generators = 0
        self.reset_calls = 0
        self.close_calls = 0
        self.failure = None
        self.reset_failure = None
        self.during_run = None

    def run_single_staged(self, srcp, outdir, **params):
        self.calls.append((srcp, outdir, params))
        def run():
            self.last_memory = None
            try:
                yield 'stage1-start', None
                if self.during_run:
                    self.during_run(params)
                if self.failure:
                    error, self.failure = self.failure, None
                    raise error
                yield 'stage3', {'memory': REPORT, 'parts': 0, 'psd': None, 'zparts': []}
            finally:
                self.last_memory = REPORT
                self.closed_generators += 1
        generator = run()
        self.generators.append(generator)
        return generator

    def reset(self):
        self.reset_calls += 1
        if self.reset_failure:
            raise self.reset_failure

    def close(self):
        self.close_calls += 1
        self.reset()


class FakeArtifacts:
    @staticmethod
    def stage_preview_layers(*args): return {'name': 'layers', 'preview': '/preview.png'}
    @staticmethod
    def stage_preview_depth(*args): return None
    @staticmethod
    def stage_preview_hair(*args): return None
    @staticmethod
    def stage_preview_parts(*args, **kwargs): return None
    @staticmethod
    def build_results(*args): return []


@pytest.fixture
def web(tmp_path):
    engine = FakeEngine()
    artifacts = SimpleNamespace(**{name: getattr(FakeArtifacts, name) for name in dir(FakeArtifacts) if not name.startswith('_')})
    manager = JobManager(tmp_path/'runs', engine=engine, artifacts=artifacts)
    app = create_app({'testing': True, 'project_root': tmp_path,
                      'recommendation': {'vram_gb': 16, 'nf4': True, 'resolution': 1536, 'export_size': 2048}}, manager)
    yield SimpleNamespace(engine=engine, manager=manager, app=app, client=app.test_client(), artifacts=artifacts)
    manager.close()


def submit(web, **fields):
    return web.client.post('/api/submit', data={'files': (io.BytesIO(b'fake image'), 'sample.png'), **fields})


def make_job(web, **fields):
    response = submit(web, **fields)
    assert response.status_code == 200, response.get_json()
    return web.manager.jobs[response.get_json()['id']]


@pytest.mark.parametrize('fields,expected', [({}, (1024, False, None)),
    ({'activation_chunk_size': '0', 'vram_trace': '1', 'vram_limit_gb': '0'}, (0, True, 0)),
    ({'activation_chunk_size': '512', 'vram_limit_gb': '12.5'}, (512, False, 12.5))])
def test_parameters_and_reports_reach_engine(web, fields, expected):
    job = make_job(web, **fields)
    web.manager.run_job(job)
    params = web.engine.calls[-1][2]
    assert (params['activation_chunk_size'], params['vram_trace'], params['vram_limit_gb']) == expected
    assert params['nf4'] is False  # Preserve HTTP's historical missing-checkbox default.
    assert callable(params['on_progress']) and callable(params['progress_cb'])
    result = web.client.get('/api/job/'+job['id']).get_json()
    assert result['status'] == 'done' and result['memory'] == REPORT
    assert web.engine.reset_calls == 0
    assert web.engine.generators[-1].gi_frame is None


@pytest.mark.parametrize('fields', [
    {'activation_chunk_size': '-1'}, {'activation_chunk_size': '1.5'}, {'activation_chunk_size': 'bad'},
    {'vram_limit_gb': '-1'}, {'vram_limit_gb': 'nan'}, {'vram_limit_gb': 'inf'}, {'vram_limit_gb': 'bad'},
])
def test_shared_validation_returns_400_without_job(web, fields):
    assert submit(web, **fields).status_code == 400
    assert not web.manager.jobs
    assert not web.manager.runs_dir.exists()


def test_no_file_rejected(web):
    assert web.client.post('/api/submit', data={}).status_code == 400


@pytest.mark.parametrize('message', ['CUDA out of memory. Tried to allocate 2 GiB', 'CPU preview failed'])
def test_nonfatal_failure_releases_generator_and_next_job_works(web, message):
    web.engine.failure = RuntimeError(message)
    first = make_job(web)
    web.manager.run_job(first)
    assert first['status'] == 'error' and first['memory'] == REPORT
    assert web.engine.generators[-1].gi_frame is None
    assert web.engine.reset_calls == 1
    assert not web.manager.worker_broken
    second = make_job(web)
    web.manager.run_job(second)
    assert second['status'] == 'done'


def test_consumer_failure_explicitly_closes_held_generator(web):
    web.artifacts.stage_preview_parts = lambda *args, **kwargs: (_ for _ in ()).throw(ValueError('preview failure'))
    job = make_job(web)
    web.manager.run_job(job)
    assert job['status'] == 'error'
    assert web.engine.closed_generators == 1
    assert web.engine.generators[0].gi_frame is None
    assert job['memory'] == REPORT


@pytest.mark.parametrize('message', ['CUDA error: an illegal memory access was encountered',
                                     'CUDA error: unknown error', 'CUDA error: unspecified launch failure'])
def test_fatal_cuda_blocks_queued_and_new_jobs(web, message):
    first, queued = make_job(web), make_job(web)
    web.engine.failure = RuntimeError(message)
    web.manager.run_job(first)
    assert first['status'] == 'error' and web.manager.worker_broken
    calls = len(web.engine.calls)
    web.manager.run_job(queued)
    assert queued['status'] == 'error' and len(web.engine.calls) == calls
    assert submit(web).status_code == 503
    state = web.client.get('/api/state').get_json()
    assert state['worker_broken'] and state['worker_error']


def test_cleanup_fatal_error_is_not_hidden(web):
    web.engine.failure = RuntimeError('CUDA out of memory')
    web.engine.reset_failure = RuntimeError('CUDA error: device-side assert triggered')
    job = make_job(web)
    web.manager.run_job(job)
    assert web.manager.worker_broken
    assert submit(web).status_code == 503


def test_final_preview_fatal_error_is_not_hidden(web):
    web.artifacts.build_results = lambda *args: (_ for _ in ()).throw(RuntimeError('CUDA error: unknown error'))
    job = make_job(web)
    web.manager.run_job(job)
    assert web.manager.worker_broken
    assert job['memory'] == REPORT


def test_structured_progress_is_monotonic_and_does_not_parse_logs(web):
    job = make_job(web)
    observed = []
    def emit(params):
        for event in [ProgressEvent('layerdiff', 'body', 1, 2), ProgressEvent('layerdiff', 'body', 2, 2),
                      ProgressEvent('layerdiff', 'head', 1, 2), ProgressEvent('layerdiff', 'head', 2, 2),
                      ProgressEvent('depth', 'depth', 1, 2), ProgressEvent('depth', 'depth', 2, 2)]:
            params['on_progress'](event)
            observed.append(job['progress'])
        params['progress_cb'](85, '拆分')
        observed.append(job['progress'])
        params['on_progress'](ProgressEvent('layerdiff', 'body', 0, 2))
        observed.append(job['progress'])
    web.engine.during_run = emit
    web.manager.run_job(job)
    assert observed[:6] == [27, 50, 65, 80, 84, 88]
    assert observed == sorted(observed)
    assert job['progress'] == 100


def test_task_logs_are_thread_filtered_without_stdout_redirection(web):
    job = make_job(web)
    original_out, original_err = sys.stdout, sys.stderr
    def emit(params):
        assert sys.stdout is original_out and sys.stderr is original_err
        logging.getLogger('seethrough.engine').info('task log 999/999')
        progress = job['progress']
        thread = threading.Thread(target=lambda: logging.getLogger('seethrough.engine').warning('foreign log'))
        thread.start(); thread.join()
        assert job['progress'] == progress
    web.engine.during_run = emit
    web.manager.run_job(job)
    lines = list(job['log'])
    assert any('task log' in line for line in lines)
    assert not any('foreign log' in line for line in lines)
    assert sys.stdout is original_out and sys.stderr is original_err


def test_worker_start_is_explicit_and_jobs_are_serial(web):
    first, second = make_job(web), make_job(web)
    entered, release = threading.Event(), threading.Event()
    def blocking(params):
        entered.set()
        assert release.wait(3)
    web.engine.during_run = blocking
    assert not web.engine.calls and web.manager._worker is None
    try:
        web.manager.start()
        worker = web.manager._worker
        web.manager.start()
        assert web.manager._worker is worker
        assert entered.wait(3)
        assert len(web.engine.calls) == 1 and second['status'] == 'queued'
    finally:
        release.set()
        web.manager.close()
    assert first['status'] == second['status'] == 'done'
    assert web.manager.queue.unfinished_tasks == 0
    assert web.engine.close_calls == 1


def test_stage3_memory_is_available_before_iterator_finishes(web):
    job = make_job(web)
    original = web.artifacts.stage_preview_parts
    seen = []
    def capture(*args, **kwargs):
        seen.append(web.client.get('/api/job/'+job['id']).get_json()['memory'])
        return original(*args, **kwargs)
    web.artifacts.stage_preview_parts = capture
    web.manager.run_job(job)
    assert seen == [REPORT]
