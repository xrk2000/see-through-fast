"""Web application adapter. Importing it does not start workers or load models."""
from .app import create_app
from .jobs import JobManager

__all__ = ['create_app', 'JobManager', 'main']


def main(argv=None):
    from .app import main as run
    return run(argv)
