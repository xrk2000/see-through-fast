"""Flask application factory; safe to import or construct without GPU activity."""
from pathlib import Path

from flask import Flask

from .jobs import JobManager

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _setting(settings, name, default=None):
    if settings is None:
        return default
    if isinstance(settings, dict):
        return settings.get(name, settings.get(name.upper(), default))
    return getattr(settings, name, default)


def create_app(settings=None, manager=None):
    root = Path(_setting(settings, 'project_root', PROJECT_ROOT)).resolve()
    runs_dir = Path(_setting(settings, 'runs_dir', root / 'webui_runs'))
    if not runs_dir.is_absolute():
        runs_dir = root / runs_dir
    app = Flask(__name__, template_folder='templates', static_folder='static')
    app.config.update(PROJECT_ROOT=str(root), RUNS_DIR=str(runs_dir.resolve()),
                      TESTING=bool(_setting(settings, 'testing', False)))
    recommendation = _setting(settings, 'recommendation')
    if recommendation is not None:
        app.config['RECOMMENDATION'] = dict(recommendation)
    app.extensions['seethrough_jobs'] = manager if manager is not None else JobManager(runs_dir)
    # Importing routes only imports standard-library/config helpers and Flask.
    from .routes import bp
    app.register_blueprint(bp)
    app.config['RUNS_DIR'] = str(app.extensions['seethrough_jobs'].runs_dir)
    return app


def main(argv=None, application=None):
    from seethrough.runtime.bootstrap import configure_allocator
    configure_allocator()
    import argparse
    import logging
    parser = argparse.ArgumentParser(description='See-through Fast WebUI')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    logging.getLogger('werkzeug').setLevel(logging.ERROR)
    app = application if application is not None else create_app()
    manager = app.extensions['seethrough_jobs']
    manager.start()
    logging.getLogger('seethrough.web').info('See-through Fast WebUI: http://%s:%s', args.host, args.port)
    try:
        app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False)
    finally:
        manager.close()
