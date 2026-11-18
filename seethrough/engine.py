"""Application orchestration. Importing or constructing an engine does not load torch."""
from contextlib import closing
import json
import logging
from pathlib import Path
import threading

from .config import InferenceConfig
from .events import InferenceEvent
from .errors import is_fatal_cuda_error

logger = logging.getLogger('seethrough.engine')
_EXECUTION_LOCK = threading.Lock()  # CUDA and the optional attention patch are process-wide.


class InferenceEngine:
    """Own pipelines and run state; inject a backend for CPU-only orchestration tests."""

    def __init__(self, backend=None):
        self._backend = backend
        self._pipes = {'layerdiff': None, 'marigold': None}
        self._pipe_config = None
        self.last_memory = None
        self.last_config = None
        self.broken = False

    @property
    def backend(self):
        if self._backend is None:
            from .backend import Backend
            self._backend = Backend()
        return self._backend

    def prepare_cache(self, key):
        if self._pipe_config is not None and self._pipe_config != key:
            self.reset()
            self.backend.cleanup_memory()
        self._pipe_config = key

    def build_layerdiff(self, *args, **kwargs):
        if self._pipes['layerdiff'] is None:
            self._pipes['layerdiff'] = self.backend.build_layerdiff(*args, **kwargs)
        return self._pipes['layerdiff']

    def build_marigold(self, *args, **kwargs):
        if self._pipes['marigold'] is None:
            self._pipes['marigold'] = self.backend.build_marigold(*args, **kwargs)
        return self._pipes['marigold']

    def ensure_on_gpu(self, name):
        self.backend.ensure_on_gpu(self._pipes.get(name))

    def offload(self, name):
        self.backend.offload(self._pipes.get(name))

    def reset(self):
        for name in self._pipes:
            self._pipes[name] = None
        self._pipe_config = None

    def close(self):
        self.reset()
        if self._backend is not None and not self.broken:
            self._backend.cleanup_memory()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self.close()
        except Exception:
            if exc_type is None:
                raise
            logger.warning('Cleanup failed while handling the original inference error')
        return False

    def run(self, srcp, out_dir, config=None, *, on_progress=None, progress_cb=None):
        config = config or InferenceConfig()
        with _EXECUTION_LOCK:
            if self.broken:
                raise RuntimeError('CUDA context is damaged; restart the process before inference')
            backend = self.backend
            trace = backend.make_trace(config.vram_trace)
            completed = False
            self.last_memory = None
            self.last_config = None
            try:
                resolved = backend.resolve(config, trace)
                self.last_config = resolved.config
                events = backend.execute(self, str(srcp), str(out_dir),
                                         **resolved.config.as_dict(), _memory_trace=trace,
                                         on_progress=on_progress, progress_cb=progress_cb)
                with closing(events):
                    for kind, payload in events:
                        yield InferenceEvent(kind, payload)
                completed = True
            except BaseException as error:
                self.broken = self.broken or is_fatal_cuda_error(error)
                try:
                    trace.mark(error='cancelled' if isinstance(error, GeneratorExit) else error)
                    backend.diagnose_error(error)
                except Exception:
                    pass  # Never mask the original CUDA error with diagnostic failures.
                raise
            finally:
                # Cached pipelines must not keep a job callback (and its arrays) alive.
                for pipe in self._pipes.values():
                    if pipe is not None and hasattr(pipe, 'step_callback'):
                        pipe.step_callback = None
                if not completed:
                    self.reset()
                try:
                    self.last_memory = trace.report()
                    try:
                        destination = Path(out_dir)
                        destination.mkdir(parents=True, exist_ok=True)
                        report = destination / (Path(srcp).stem + '_memory.json')
                        report.write_text(json.dumps(self.last_memory, indent=2), encoding='utf-8')
                    except (OSError, TypeError, ValueError) as error:
                        logger.warning('Could not write memory diagnostics: %s', error)
                finally:
                    backend.restore_attention()

    def run_single_staged(self, srcp, out_dir, *, on_progress=None, progress_cb=None, **kwargs):
        """Compatibility event stream; new callers may use run() and typed events."""
        kwargs.pop('_memory_trace', None)  # Former private implementation argument.
        config = InferenceConfig(**kwargs)
        with closing(self.run(srcp, out_dir, config, on_progress=on_progress,
                              progress_cb=progress_cb)) as events:
            for event in events:
                yield event.as_legacy_tuple()
