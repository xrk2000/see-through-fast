"""Compatibility launcher for the See-through Web application.

Use ``create_app`` / ``JobManager`` for embedding. Importing this module creates
only a lightweight Flask application; it does not start a worker or load torch.
"""
from seethrough.runtime.bootstrap import configure_allocator
configure_allocator()

from seethrough.web import JobManager, create_app
from seethrough.web.jobs import RESTART_HINT, STAGES, fatal_cuda_error

app = create_app()
_manager = app.extensions['seethrough_jobs']
APP_DIR = app.config['PROJECT_ROOT']
RUNS_DIR = str(_manager.runs_dir)
JOBS = _manager.jobs
JOB_QUEUE = _manager.queue
JOB_LOCK = _manager.lock


def new_job(cfg, filenames):
    return _manager.new_job(cfg, filenames)


def run_job(job):
    return _manager.run_job(job)


def log(job, line):
    return _manager.log(job, line)


def __getattr__(name):
    if name == 'WORKER_BROKEN':
        return _manager.worker_broken
    raise AttributeError(name)


def main(argv=None):
    from seethrough.web.app import main as run
    return run(argv, application=app)


if __name__ == '__main__':
    main()
