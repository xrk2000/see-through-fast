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
    default_image = _setting(settings, 'default_image')
    if default_image:
        # Only an operator-configured local file is exposed, never a request path.
        default_image = Path(default_image)
        if not default_image.is_absolute():
            default_image = root / default_image
        app.config['DEFAULT_IMAGE'] = str(default_image.resolve())
    recommendation = _setting(settings, 'recommendation')
    if recommendation is not None:
        app.config['RECOMMENDATION'] = dict(recommendation)
    app.extensions['seethrough_jobs'] = manager if manager is not None else JobManager(runs_dir)
    # Importing routes only imports standard-library/config helpers and Flask.
    from .routes import bp
    app.register_blueprint(bp)
    app.config['RUNS_DIR'] = str(app.extensions['seethrough_jobs'].runs_dir)
    return app


def _browser_url(host, port):
    host = {'0.0.0.0': '127.0.0.1', '::': '::1'}.get(host, host)
    if ':' in host and not host.startswith('['):
        host = f'[{host}]'
    return f'http://{host}:{port}'


def _open_browser(url):
    import logging
    import webbrowser
    try:
        if webbrowser.open(url):
            return
    except Exception:
        logging.getLogger('seethrough.web').debug('Browser launch failed', exc_info=True)
    logging.getLogger('seethrough.web').warning('Please open the WebUI manually: %s', url)


def _warm_runtime(app):
    '''Pre-import torch and cache the GPU recommendation in the background.

    The index route and /api/env otherwise pay the first torch import plus CUDA
    probe synchronously, so the browser shows a blank page for several seconds
    on cold starts. Failures here are non-fatal: the request path recomputes.
    '''
    import logging
    try:
        import torch  # noqa: F401
        from seethrough.runtime.hardware import nf4_supported, recommend_config
        rec = dict(recommend_config())
        if rec.get('nf4') and not nf4_supported():
            rec['nf4'] = False
        app.config['RECOMMENDATION'] = rec
    except Exception:
        logging.getLogger('seethrough.web').debug('runtime warm-up skipped', exc_info=True)


def main(argv=None, application=None):
    from seethrough.runtime.bootstrap import configure_allocator
    configure_allocator()
    import argparse
    import logging
    parser = argparse.ArgumentParser(description='See-through Fast WebUI')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--open-browser', action=argparse.BooleanOptionalAction, default=False,
                        help='open the WebUI in the default browser after binding the server')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    logging.getLogger('werkzeug').setLevel(logging.ERROR)
    app = application if application is not None else create_app()
    manager = app.extensions['seethrough_jobs']
    manager.start()
    if not app.config.get('TESTING'):
        from threading import Thread
        Thread(target=_warm_runtime, args=(app,), daemon=True).start()
    try:
        if args.open_browser:
            from threading import Thread
            from werkzeug.serving import make_server
            with make_server(args.host, args.port, app, threaded=True) as server:
                url = _browser_url(args.host, server.server_port)
                logging.getLogger('seethrough.web').info('See-through Fast WebUI: %s', url)
                Thread(target=_open_browser, args=(url,), daemon=True).start()
                server.serve_forever()
        else:
            logging.getLogger('seethrough.web').info('See-through Fast WebUI: http://%s:%s', args.host, args.port)
            app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False)
    finally:
        manager.close()
