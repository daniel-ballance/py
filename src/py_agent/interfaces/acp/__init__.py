"""Run Py as an ACP stdio agent."""

import asyncio
import os
import sys
from collections.abc import Generator
from contextlib import contextmanager, nullcontext, redirect_stdout, suppress
from pathlib import Path
from typing import TextIO

from acp import stdio_streams
from acp.experimental import AgentProtocolRouter

from py_agent._shims.agent_client_protocol.runtime import acp_v1_handler
from py_agent.interfaces.acp.agent import AcpAgent, Host, Sessions
from py_agent.interfaces.acp.v1 import LegacyAgent


@contextmanager
def protocol_stdout() -> Generator[TextIO]:
    """Give the protocol a descriptor of its own and send everything else on fd 1 to stderr.

    A print is redirected in Python, but a child process, a C library or `os.write(1, ...)`
    writes to the descriptor. One such line between two frames ends the client's session.
    The private descriptor is not inherited by child processes.
    """
    sys.stdout.flush()
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as protocol:
        os.dup2(2, 1)
        yield protocol


async def serve(host: Host, *, version: str, workspace: Path | None = None) -> None:
    """Serve on stdio. Windows keeps its shared stdout: the SDK writes to it from a thread."""
    reserve = protocol_stdout if sys.platform != "win32" else nullcontext
    with reserve() as protocol:
        with redirect_stdout(protocol or sys.stdout):
            reader, writer = await stdio_streams(limit=50 * 1024 * 1024)
        with redirect_stdout(sys.stderr if protocol else sys.stdout):
            await serve_connection(host, reader, writer, version=version, workspace=workspace)


async def serve_connection(
    host: Host,
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    version: str,
    workspace: Path | None = None,
) -> None:
    sessions = Sessions(host, workspace)
    router = AgentProtocolRouter(
        v1=lambda client: acp_v1_handler(LegacyAgent(client, sessions, version)),
        v2=lambda client: AcpAgent(client, sessions, version),
    )
    try:
        await router.run(writer, reader)
    finally:
        writer.close()
        with suppress(ConnectionError):
            await writer.wait_closed()
        await sessions.shutdown()
