"""SHIM(uvicorn): Keep the host's signal handlers when serving the FastMCP bridge.

uvicorn.Config lacks a flag to skip process-wide SIGINT/SIGTERM capture.

Remove when: review-by: 2027-06-01
"""

from contextlib import nullcontext
from typing import Any, cast

lazy import uvicorn


def disable_uvicorn_signal_handlers(server: uvicorn.Server) -> None:
    """Prevent an in-process uvicorn.Server from replacing the host app's signal handlers."""
    cast("Any", server).capture_signals = nullcontext
