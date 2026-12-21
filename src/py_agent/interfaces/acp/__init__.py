"""Run Py as an ACP stdio agent."""

import asyncio
import sys
from contextlib import redirect_stdout, suppress
from pathlib import Path

from acp import stdio_streams
from acp.experimental import AgentProtocolRouter

from py_agent._shims.agent_client_protocol.runtime import acp_v1_handler
from py_agent.interfaces.acp.agent import AcpAgent, Host, Sessions
from py_agent.interfaces.acp.v1 import LegacyAgent


async def serve(host: Host, *, version: str, workspace: Path | None = None) -> None:
    reader, writer = await stdio_streams(limit=50 * 1024 * 1024)
    with redirect_stdout(sys.stderr if sys.platform != "win32" else sys.stdout):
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
