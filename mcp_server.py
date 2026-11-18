# -*- coding: utf-8 -*-
"""Compatibility entry point; MCP protocol and state live in seethrough.mcp."""
from seethrough.mcp import (
    main, handle, log, tool_recommend, tool_submit, tool_status, tool_wait,
    tool_jobs, tool_artifacts,
)


def __getattr__(name):
    # Forward legacy read access without creating another configuration/state copy.
    from seethrough import mcp
    return getattr(mcp, name)


if __name__ == '__main__':
    main()
