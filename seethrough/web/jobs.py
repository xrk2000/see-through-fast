"""Task ownership and serial execution for the Web adapter (no torch imports)."""
from collections import deque
from contextlib import closing
from copy import deepcopy
import gc
import logging
from pathlib import Path
import queue
import re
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
            if job.get('kind') == 'export':
                self._run_export(job)
            else:
                self._run_job(job)

    def new_export_job(self, job, srcname, target, upscaler):
        '''从已完成任务派生按需导出任务:入同一工作队列(GPU 串行),
        产物写回父任务的 out 目录,不新建任务文件夹。'''
        with self.lock:
            if self.worker_broken:
                raise RuntimeError(RESTART_HINT)
            if self._closing:
                raise RuntimeError('任务队列已关闭')
        jid = time.strftime('%m%d-%H%M%S') + '-x' + uuid.uuid4().hex[:5]
        label = f'{srcname} · 超分 {target}×{target}' + ('' if upscaler == 'off' else f' · {upscaler}')
        return {
            'id': jid, 'status': 'queued', 'kind': 'export', 'parent': job['id'],
            'src': srcname, 'cfg': {'export_size': target, 'upscaler': upscaler},
            'files': [label], 'stage': '排队中', 'progress': 0, 'log': deque(maxlen=500),
            'results': [], 'dir': job['dir'], 't0': None, 't1': None,
            'error': '', 'memory': None,
        }

    def _run_export(self, job):
        '''超分(原任务第四阶段):读取父任务落盘的 stage3 部件,按目标画布/超分重建 PSD。
        导出任务本身只是队列串行的内部载体(WebUI 不显示),进度/错误日志写入父任务。'''
        parent = self.jobs.get(job.get('parent'))
        log_to = parent if parent is not None else job
        self._update(job, status='running', t0=time.time(), stage='超分 · 准备', progress=5)
        self.log(log_to, f'[webui] 开始超分(第四阶段): {job["src"]} → '
                         f'{job["cfg"]["export_size"]}×{job["cfg"]["export_size"]} · {job["cfg"]["upscaler"]}')
        notes = [0]
        try:
            from .deferred import export_from_manifest

            def on_note(text):
                notes[0] += 1
                # 「部件 i/n」文字映射为真实进度(10% 装载 → 85% 超分完成),
                # 其余阶段沿用旧的按次数推进
                m = re.search(r'(\d+)\s*/\s*(\d+)', text)
                if m and int(m.group(2)) > 0:
                    progress = int(10 + 75 * int(m.group(1)) / int(m.group(2)))
                else:
                    progress = min(90, 10 + notes[0] * 20)
                self._update(job, stage=f'超分 · {text}', progress=progress)

            def on_log(line):
                # SeedVR2 子进程日志行(装载/分块推理/崩溃输出)进父任务日志
                self.log(log_to, f'[seedvr2] {line}')

            result = export_from_manifest(job['dir'], job['src'],
                                          job['cfg']['export_size'], job['cfg']['upscaler'],
                                          progress_cb=on_note, log_cb=on_log)
            if result.get('noop'):
                self.log(log_to, f'[webui] {job["src"]} {result["size"]} 无超分导出已存在,直接复用')
            else:
                self.log(log_to, f'[webui] {job["src"]} -> {result["size"]}×{result["size"]}'
                              f'({result["label"]}), {result["seconds"]:.1f}s')
            final = self.artifacts.build_results(job, str(Path(job['dir']) / 'out'),
                                                 psd_names=[Path(result['psd']).name])
            # 产物实际写在父任务目录(build_results 按导出任务 id 拼 URL 会 404):
            # 一律改回父任务 id 前缀,MCP status/artifacts 才能取到可解析的链接
            parent_id = job.get('parent')
            if parent_id:
                for r in final:
                    for key in ('psd', 'depth', 'json', 'preview', 'sheet', 'viewer'):
                        if r.get(key):
                            r[key] = (r[key].replace(f"/runs/{job['id']}/", f"/runs/{parent_id}/")
                                      .replace(f"/viewer/{job['id']}/", f"/viewer/{parent_id}/"))
            parts_name = result.get('parts_name')
            if parts_name:
                for r in final:
                    r['viewer'] = f"/viewer/{job['parent']}/{parts_name}#parts"
                    r['vlabel'] = 'SR 部件查看器'
            self._update(job, results=final, status='done', progress=100, stage='完成')
            if not result.get('noop'):
                self._record_sr(job, result)
        except (Exception, SystemExit) as error:
            self._error(job, error)
            self.log(log_to, f'[webui] 超分失败: {error}')
            self.log(job, traceback.format_exc())
        finally:
            self._update(job, t1=time.time())

    def _record_sr(self, job, result):
        '''超分/重采样导出完成后把结果摘要回填父任务(主页下载按钮与前后对比用)。
        URL 一律用父任务 jid 前缀;parts_name 为空(同尺寸)时不记录。'''
        parts_name = result.get('parts_name')
        parent_id = job.get('parent')
        if not parts_name or not parent_id:
            return
        with self.lock:
            parent = self.jobs.get(parent_id)
            if parent is None:
                return
            psd_name = Path(result['psd']).name
            info = {'src': job['src'], 'size': result['size'],
                    'upscaler': result['upscaler'], 'label': result['label'],
                    'parts': parts_name,
                    'psd': f'/runs/{parent_id}/out/{psd_name}',
                    'viewer': f'/viewer/{parent_id}/{parts_name}#parts',
                    'seconds': round(result['seconds'], 1), 't': time.time()}
            depth_name = Path(result['depth']).name if result.get('depth') else None
            if depth_name and (Path(job['dir']) / 'out' / depth_name).is_file():
                info['depth'] = f'/runs/{parent_id}/out/{depth_name}'
            preview_name = f'preview_{psd_name[:-4]}.png'
            if (Path(job['dir']) / 'out' / preview_name).is_file():
                info['preview'] = f'/runs/{parent_id}/out/{preview_name}'
            parent.setdefault('sr', {})[job['src']] = info
        self.log(parent, f'[webui] 超分完成: {job["src"]} -> {info["size"]}×{info["size"]}'
                         f'({info["label"]}), 下载 PSD 将使用超分版本')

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
                            self.artifacts.stage_preview_parts(job, payload.get('zparts') or [], srcname,
                                                               frame=payload.get('frame'))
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
