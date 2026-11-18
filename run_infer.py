"""Backward-compatible CLI/library entry point for See-through Fast."""
from seethrough.runtime.bootstrap import configure_allocator
configure_allocator()


def __getattr__(name):
    from seethrough import compat
    return getattr(compat, name)


def main(argv=None):
    from seethrough.cli import main as cli_main
    return cli_main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
