"""One lazy Pydantic AI toolset per configured MCP server and Py runtime.

Field annotations are evaluated when a dataclass is built, so a field names the MCP stack
through a type alias: naming the lazy import itself would load FastMCP while the agent starts.
"""

import asyncio
import os
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path

from pydantic_ai import ModelRetry, ToolFailed
lazy from fastmcp.client.transports import StdioTransport
lazy from mcp.types import Tool
lazy from pydantic_ai.mcp import MCPToolset, MCPToolsetClient

from py_agent.config import McpServerConfig
from py_agent.plugins.contracts import McpFactory

type Toolset = MCPToolset[None]

DISCOVERY_TIMEOUT = 10
MAX_DISCOVERIES = 5


class _MissingFactoryError(LookupError):
    """The configured name has no in-process provider."""


def _visible(tool: Tool) -> bool:
    """Honor MCP Apps model visibility even for direct calls from Code Mode."""
    match tool.meta:
        case {"ui": {"visibility": list() as audiences}}:
            return "model" in audiences
        case _:
            return True


def _error(exc: Exception) -> str:
    """Transport exception text can contain HTTP credentials or command arguments."""
    while isinstance(exc, ExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    if isinstance(exc, TimeoutError):
        return "timed out"
    if isinstance(exc, FileNotFoundError):
        return "command not found"
    if isinstance(exc, _MissingFactoryError):
        return "missing in-process factory"
    return type(exc).__name__


@dataclass
class Server:
    name: str
    config: McpServerConfig
    workspace: Path
    factory: McpFactory | None
    _stack: AsyncExitStack = field(default_factory=AsyncExitStack)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _client: Toolset | None = None
    _count: int = 0
    _error: str = ""
    _closed: bool = False

    @property
    def status(self) -> str:
        if self._error:
            return self._error
        if self._client is None:
            return "idle"
        if not self._client.client.is_connected():
            return "disconnected"
        return f"connected · {self._count} tool" + ("" if self._count == 1 else "s")

    def _transport(self) -> MCPToolsetClient:
        if self.config.url is not None:
            return str(self.config.url)
        if self.config.command is not None:
            return StdioTransport(
                command=self.config.command,
                args=self.config.args,
                env=self.config.env,
                cwd=str(self.workspace),
                keep_alive=False,
                log_file=Path(os.devnull),
            )
        if self.factory is None:
            raise _MissingFactoryError
        return self.factory()

    async def _disconnect(self) -> None:
        self._client = None
        await self._stack.aclose()

    async def close(self) -> None:
        async with self._lock:
            self._closed = True
            await self._disconnect()

    async def _discover(self, *, refresh: bool = False) -> dict[str, Tool]:
        """Read the client's notification-aware cache under this server's lock."""
        if self._closed:
            msg = "MCP runtime closed."
            raise RuntimeError(msg)
        try:
            async with asyncio.timeout(DISCOVERY_TIMEOUT):
                if refresh:
                    await self._disconnect()
                if self._client is None:
                    client = MCPToolset[None](
                        self._transport(),
                        id=self.name,
                        headers=self.config.headers or None,
                        include_instructions=False,
                        tool_error_behavior="failed",
                    )
                    self._client = await self._stack.enter_async_context(client)
                listed = await self._client.list_tools()
        except Exception as exc:
            self._error = f"discovery failed ({_error(exc)})"
            await self._disconnect()
            msg = f"{self.name}: {self._error}"
            raise RuntimeError(msg) from exc
        allowed = self.config.allowed_tools
        tools = {
            t.name: t for t in listed if (allowed is None or t.name in allowed) and _visible(t)
        }
        self._count = len(tools)
        self._error = ""
        return tools

    async def discover(self, *, refresh: bool = False) -> dict[str, Tool]:
        """Let global search skip a busy server without cancelling its in-flight tool."""
        try:
            await asyncio.wait_for(self._lock.acquire(), DISCOVERY_TIMEOUT)
        except TimeoutError as exc:
            msg = f"{self.name}: busy (timed out)"
            raise RuntimeError(msg) from exc
        try:
            return await self._discover(refresh=refresh)
        finally:
            self._lock.release()

    async def call(self, tool: str, arguments: dict[str, object]) -> object:
        async with self._lock:
            if tool not in await self._discover() or self._client is None:
                msg = f"Unknown or unavailable tool: {self.name}.{tool}"
                raise LookupError(msg)
            try:
                return await self._client.direct_call_tool(tool, arguments)
            except ModelRetry, ToolFailed:
                raise
            except Exception as exc:
                self._error = f"call failed ({_error(exc)})"
                await self._disconnect()
                msg = f"{self.name}.{tool}: {self._error}. Check the outcome before retrying."
                raise RuntimeError(msg) from exc
