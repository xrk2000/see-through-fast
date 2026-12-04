"""Task ownership and serial execution for the Web adapter (no torch imports)."""
from collections import deque
from contextlib import closing
from copy import deepcopy
import gc
import logging
from pathlib import Path
import queue
import threading
import time
import traceback
import uuid

from seethrough.events import ProgressEvent
from seethrough.errors import is_fatal_cuda_error as fatal_cuda_error

RESTART_HINT = 'GPU 状态异常，请重启 WebUI 后再提交任务。'
# 进度占比按实际耗时分配:阶段 1(图层去噪,含首次加载)最慢,阶段 2/3 较快
STAGES = {
    'layerdiff': ('阶段 1/3 · LayerDiff 图层(含首次加载)', 5, 80),
    'depth': ('阶段 2/3 · Marigold 深度', 80, 88),
    'extract': ('阶段 3/3 · 拆分 + 导出 PSD', 88, 92),
}
LOGGER = logging.getLogger('seethrough.web')


def _default_engine():
    from seethrough.engine import InferenceEngine
    return InferenceEngine()


class TaskLogHandler(logging.Handler):
    """Capture only seethrough records emitted by this task's worker thread."""
    def __init__(self, manager, job, thread_id):
        super().__init__(logging.INFO)
        self.manager, self.job, self.thread_id = manager, job, thread_id
        self.setFormatter(logging.Formatter('%(message)s'))

    def filter(self, record):
        return record.thread == self.thread_id

    def emit(self, record):
        self.manager.log(self.job, self.format(record))


class JobManager:
    """One queue, engine and worker per application; construction has no I/O."""
    def __init__(self, runs_dir, engine=None, engine_factory=None, artifacts=None):
        self.runs_dir = Path(runs_dir).resolve()
        self.jobs = {}
        self.queue = queue.Queue()
        self.lock = threading.RLock()
        self.artifact_lock = threading.Lock()
        self.worker_broken = ''
        self._engine = engine
        self._engine_factory = engine_factory or _default_engine
        self._artifacts = artifacts
        self._worker = None
        self._execution_lock = threading.Lock()
        self._closing = False
        self._engine_closed = False

    @property
    def engine(self):
        if self._engine is None:
            self._engine = self._engine_factory()
        return self._engine

    @property
    def artifacts(self):
        if self._artifacts is None:
            from . import artifacts
            self._artifacts = artifacts
        return self._artifacts

    def new_job(self, cfg, filenames):
        with self.lock:
            if self.worker_broken:
                raise RuntimeError(RESTART_HINT)
            if self._closing:
                raise RuntimeError('任务队列已关闭')
        jid = time.strftime('%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]
        folder = self.runs_dir / jid
        job = {
            'id': jid, 'status': 'queued', 'cfg': dict(cfg), 'files': list(filenames),
            'stage': '排队中', 'progress': 0, 'log': deque(maxlen=500), 'results': [],
            'dir': str(folder), 't0': None, 't1': None, 'error': '', 'memory': None,
        }
        (folder / 'in').mkdir(parents=True)
        (folder / 'out').mkdir()
        return job

    def enqueue(self, job):
        with self.lock:
            if self.worker_broken:
                raise RuntimeError(RESTART_HINT)
            if self._closing:
                raise RuntimeError('任务队列已关闭')
            self.jobs[job['id']] = job
            self.queue.put(job['id'])

    def add_job(self, job):
        '''注册一个已存在的任务(如导入的项目),使其出现在任务列表;不入队执行。'''
        with self.lock:
            if self._closing:
                raise RuntimeError('任务队列已关闭')
            if job['id'] in self.jobs:
                raise ValueError(f'任务 {job["id"]} 已存在')
            self.jobs[job['id']] = job

    def _write_project_file(self, job, folder, names, cfg):
        '''任务完成时写出 project.json(项目文件元数据,导入端校验与恢复依赖它)。'''
        from utils.io_utils import dict2json
        payload = {
            'format': 'see-through-project', 'version': 1, 'id': job['id'],
            'created': time.time(), 'files': list(names), 'cfg': dict(cfg),
            't0': job.get('t0'), 't1': time.time(), 'memory': job.get('memory'),
        }
        try:
            dict2json(payload, str(folder / 'project.json'))
        except (OSError, TypeError, ValueError) as error:
            self.log(job, f'[webui] 项目文件写入失败: {error}')

    def log(self, job, message):
        with self.lock:
            for line in str(message).splitlines():
                if line.strip():
                    job['log'].append(line.rstrip())

    def _update(self, job, **changes):
        with self.lock:
            job.update(changes)

    def _progress(self, job, pct, stage=None):
        with self.lock:
            count = max(1, job.get('_image_count', 1))
            index = job.get('_image_index', 0)
            overall = int((index * 92 + min(92, max(0, pct))) / count)
            job['progress'] = max(job['progress'], overall)
            if stage is not None:
                job['stage'] = stage

    def on_progress(self, job, event: ProgressEvent):
        if job['status'] != 'running' or event.stage not in STAGES:
            return
        name, start, end = STAGES[event.stage]
        if event.stage == 'layerdiff':
            if event.substage == 'body':
                end = 50
            elif event.substage == 'head':
                start = 50
        fraction = min(1, max(0, event.current / event.total)) if event.total > 0 else 0
        suffix = f' · {event.substage} {event.current}/{event.total}' if event.total > 0 else ''
        self._progress(job, start + (end - start) * fraction, name + suffix)

    def _stage3_progress(self, job):
        return lambda pct, note: self._progress(job, min(91, max(88, pct)), f'阶段 3/3 · 拆分导出 · {note}')

    def _error(self, job, error):
        with self.lock:
            if fatal_cuda_error(error):
                self.worker_broken = RESTART_HINT
            message = f'参数错误: {error}' if isinstance(error, SystemExit) else f'{type(error).__name__}: {error}'
            if self.worker_broken:
                message += ' · ' + RESTART_HINT
            job.update(status='error', error=message)
        self.log(job, '[webui] ' + message)

    def _capture_memory(self, job):
        if self._engine is not None and self._engine.last_memory is not None:
            self._update(job, memory=self._engine.last_memory)

    def run_job(self, job):
        # Also serialize explicit calls used by integrations/tests, not only queue work.
        with self._execution_lock:
            if self.worker_broken:
                self._update(job, status='error', error=RESTART_HINT, stage='需要重启 WebUI',
                             t0=time.time(), t1=time.time())
                self.log(job, '[webui] ' + RESTART_HINT)
                return
            self._run_job(job)

    def _run_job(self, job):
        self._update(job, status='running', t0=time.time(), stage='加载模型 / 准备', progress=2)
        folder = Path(job['dir'])
        failed = False
        staged = payload = None
        task_logger = logging.getLogger('seethrough')
        previous_level = task_logger.level
        handler = TaskLogHandler(self, job, threading.get_ident())
        task_logger.addHandler(handler)
        task_logger.setLevel(logging.INFO)
        try:
            cfg = job['cfg']
            params = dict(cfg)
            params['decode_batch'] = cfg.get('decode_batch', 1)
            params['disable_progressbar'] = True
            params['progress_cb'] = self._stage3_progress(job)
            params['on_progress'] = lambda event: self.on_progress(job, event)
            names = sorted(path.name for path in (folder / 'in').iterdir() if path.is_file())
            results_extra = []
            for index, name in enumerate(names):
                srcname = Path(name).stem
                self._update(job, _image_count=len(names), _image_index=index)
                with closing(self.engine.run_single_staged(str(folder / 'in' / name), str(folder / 'out'), **params)) as staged:
                    for key, payload in staged:
                        if key.endswith('-start'):
                            mark = {'stage1-start': 'layerdiff', 'stage2-start': 'depth', 'stage3-start': 'extract'}.get(key)
                            if mark:
                                self._update(job, _stage=mark)
                                stage_name, start, _ = STAGES[mark]
                                self._progress(job, start, stage_name)
                        elif key == 'stage1':
                            results_extra.append(self.artifacts.stage_preview_layers(job, payload['layers'], payload['fullpage'], srcname))
                            self._update(job, results=list(results_extra))
                            self._progress(job, 80)
                        elif key == 'stage2':
                            entry = self.artifacts.stage_preview_depth(job, payload['depths'], srcname)
                            if entry:
                                results_extra.append(entry)
                            self._update(job, results=list(results_extra))
                            self._progress(job, 88, '阶段 3/3 · 拆分 + 导出 PSD')
                        elif key == 'stage3':
                            self._update(job, memory=payload.get('memory'))
                            entry = self.artifacts.stage_preview_hair(job, payload.get('hair'), srcname)
                            if entry:
                                results_extra.append(entry)
                            self.artifacts.stage_preview_parts(job, payload.get('zparts') or [], srcname)
                            if payload.get('zparts_nosr'):
                                self.artifacts.stage_preview_parts(job, payload['zparts_nosr'], srcname,
                                                                   subdir='stage3_parts_nosr')
                            results_extra.append({
                                'name': f'{srcname} · 完成({payload["parts"]} 部件)',
                                'psd': f'/runs/{job["id"]}/out/{Path(payload["psd"]).name}' if payload['psd'] else None,
                            })
                            self._update(job, results=list(results_extra))
                            self._progress(job, 92)
                self._capture_memory(job)
            self._update(job, progress=96, stage='生成最终预览')
            final = self.artifacts.build_results(job, str(folder / 'out'))
            # Keep intermediate previews while replacing completion placeholders.
            previews = [item for item in results_extra if 'preview' in item or 'viewer' in item]
            with self.artifact_lock:
                self._write_project_file(job, folder, names, cfg)
                self._update(job, results=previews + final, status='done', progress=100, stage='完成')
        except (Exception, SystemExit) as error:
            failed = True
            self._error(job, error)
            self.log(job, traceback.format_exc())
            self._capture_memory(job)
        finally:
            task_logger.removeHandler(handler)
            task_logger.setLevel(previous_level)
            handler.close()
            with self.lock:
                for key in ('_stage', '_image_index', '_image_count'):
                    job.pop(key, None)
        # No exception/traceback or generator references survive into engine cleanup.
        staged = payload = None
        if failed:
            gc.collect()
            if self._engine is not None:
                try:
                    if self.worker_broken:
                        self.engine.reset()
                    else:
                        self.engine.close()
                except Exception as error:
                    self._error(job, error)
        self._update(job, t1=time.time())

    def snapshot(self, jid=None, log_lines=40):
        with self.lock:
            if jid is not None:
                job = self.jobs.get(jid)
                return self._serialize(job, log_lines) if job is not None else None
            return [self._serialize(job, log_lines) for job in self.jobs.values()]

    @staticmethod
    def _serialize(job, log_lines):
        result = deepcopy({key: value for key, value in job.items() if key != 'log' and not key.startswith('_')})
        result['log_tail'] = list(job['log'])[-log_lines:]
        return result

    def start(self):
        with self.lock:
            if self._closing:
                raise RuntimeError('任务队列已关闭')
            if self._worker is not None and self._worker.is_alive():
                return
            self._worker = threading.Thread(target=self._work, name='seethrough-web-worker', daemon=True)
            self._worker.start()

    def _work(self):
        try:
            while True:
                jid = self.queue.get()
                try:
                    if jid is None:
                        return
                    with self.lock:
                        job = self.jobs.get(jid)
                    if job is not None:
                        self.run_job(job)
                finally:
                    self.queue.task_done()
        finally:
            self._close_engine()

    def _close_engine(self):
        if self._engine is not None and not self._engine_closed:
            self._engine_closed = True
            try:
                if self.worker_broken:
                    self._engine.reset()
                else:
                    self._engine.close()
            except Exception as error:
                if fatal_cuda_error(error):
                    self.worker_broken = RESTART_HINT
                LOGGER.error('关闭推理引擎失败: %s', error)

    def close(self, wait=True):
        with self.lock:
            if not self._closing:
                self._closing = True
                if self._worker is not None and self._worker.is_alive():
                    self.queue.put(None)
            worker = self._worker
        if worker is not None and worker.is_alive():
            if wait and worker is not threading.current_thread():
                worker.join()
        else:
            with self._execution_lock:
                self._close_engine()
