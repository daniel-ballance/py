"""In-process localhost FastMCP Streamable HTTP bridge with queue-suspended tool handoff."""

import asyncio
import json
import secrets
import socket
from collections.abc import Sequence
from typing import Self

import uvicorn
from fastmcp import FastMCP
from fastmcp.telemetry import suppress_fastmcp_telemetry
from pydantic_ai.tools import ToolDefinition
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from py_agent._shims.fastmcp.tools import (
    BridgedToolOutput,
    create_bridged_fastmcp_tool,
)
from py_agent._shims.uvicorn.signals import disable_uvicorn_signal_handlers
from py_agent.providers._bridge_turns import BridgeTurnCoordinator

SHUTDOWN_TIMEOUT_SECONDS = 3.0
STARTUP_POLL_SECONDS = 0.01


class _BearerAuthMiddleware:
    """Reject HTTP requests lacking the per-session random Bearer token."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        token_box: list[str],
        token: str,
        coordinator: BridgeTurnCoordinator,
    ) -> None:
        self._app = app
        self._token_box = token_box
        self._token = token
        self._expected = f"Bearer {token}"
        self._coordinator = coordinator

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            request = Request(scope, receive)
            if self._token != self._token_box[0] or not secrets.compare_digest(
                request.headers.get("authorization", ""), self._expected
            ):
                response = JSONResponse({"error": "unauthorized"}, status_code=401)
                await response(scope, receive, send)
                return
        ctx_token = self._coordinator.bind_http_turn()
        try:
            with suppress_fastmcp_telemetry():
                await self._app(scope, receive, send)
        finally:
            self._coordinator.unbind_http_turn(ctx_token)


class FastMCPToolBridge:
    """Localhost FastMCP Streamable HTTP server suspending tool calls on asyncio Futures."""

    def __init__(self, *, server_name: str = "py", ignore_tool_summary: bool = False) -> None:
        self._server_name = server_name
        self._token_box = [secrets.token_urlsafe(32)]
        self._mcp = FastMCP(server_name)
        self._registered_tools: set[str] = set()
        self._tool_signatures: dict[str, tuple[str, str]] = {}
        self.turns = BridgeTurnCoordinator(ignore_tool_summary=ignore_tool_summary)
        self._socket: socket.socket | None = None
        self._server: uvicorn.Server | None = None
        self._serve_task: asyncio.Task[None] | None = None
        self._port: int | None = None

    @property
    def server_name(self) -> str:
        """Return the MCP server name registered with the backend harness."""
        return self._server_name

    @property
    def url(self) -> str:
        """Return the bound localhost Streamable HTTP endpoint URL."""
        if self._port is None:
            msg = "FastMCPToolBridge has not been started yet."
            raise RuntimeError(msg)
        return f"http://127.0.0.1:{self._port}/mcp"

    @property
    def headers(self) -> dict[str, str]:
        """Return the per-session Bearer authorization header."""
        return {"Authorization": f"Bearer {self._token_box[0]}"}

    @property
    def mcp_http_config(self) -> dict[str, object]:
        """Return standard HTTP MCP server config accepted by Claude Agent SDK and ACP."""
        return {"type": "http", "url": self.url, "headers": self.headers}

    def mcp_tool_prefix(self) -> str:
        """Return Claude Code's MCP tool prefix."""
        return f"mcp__{self._server_name}__"

    def strip_prefix(self, name: str) -> str:
        """Strip `mcp__<server>__` back to Py's tool name."""
        return name.removeprefix(self.mcp_tool_prefix())

    async def _handle_bridged_call(
        self,
        tool_name: str,
        arguments: dict[str, object],
    ) -> BridgedToolOutput:
        payload = await self.turns.await_tool_result(tool_name, arguments)
        images = tuple((image.media_type, image.base64) for image in payload.images)
        return payload.content, images, payload.is_error

    def adds_tools(self, tool_defs: Sequence[ToolDefinition]) -> bool:
        """Return True when a live backend would need a restart to see some of these tools."""
        return any(td.name not in self._registered_tools for td in tool_defs)

    def sync_tools(self, tool_defs: Sequence[ToolDefinition]) -> None:
        """Mirror tool_defs onto the live FastMCP server."""
        desired = {td.name: td for td in tool_defs}
        for obsolete in self._registered_tools - desired.keys():
            self._remove_tool_quietly(obsolete)
            self._tool_signatures.pop(obsolete, None)
        for name, td in desired.items():
            schema = td.parameters_json_schema or {"type": "object", "properties": {}}
            description = td.description or ""
            sig = (description, json.dumps(schema, sort_keys=True, ensure_ascii=False, default=str))
            if name in self._registered_tools and self._tool_signatures.get(name) == sig:
                continue
            if name in self._registered_tools:
                self._remove_tool_quietly(name)
            self._mcp.add_tool(
                create_bridged_fastmcp_tool(
                    name=name,
                    description=description,
                    parameters=schema,
                    handler=self._handle_bridged_call,
                )
            )
            self._tool_signatures[name] = sig
        self._registered_tools = set(desired)
        self.turns.set_tool_properties(
            {
                name: set((td.parameters_json_schema or {}).get("properties", {}))
                for name, td in desired.items()
            }
        )

    def _remove_tool_quietly(self, name: str) -> None:
        try:
            self._mcp.local_provider.remove_tool(name)
        except KeyError:
            return

    async def start(self) -> None:
        """Bind an ephemeral localhost port and serve FastMCP in the background."""
        if self._serve_task is not None:
            return
        try:
            await self._start_server()
        except BaseException:
            await self.stop()
            raise

    async def _start_server(self) -> None:
        sock = self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(128)
        self._port = sock.getsockname()[1]
        token = secrets.token_urlsafe(32)
        self._token_box[0] = token
        asgi_app = self._mcp.http_app(
            path="/mcp",
            stateless_http=True,
            middleware=[
                Middleware(
                    _BearerAuthMiddleware,
                    token_box=self._token_box,
                    token=token,
                    coordinator=self.turns,
                )
            ],
        )
        config = uvicorn.Config(
            asgi_app,
            host="127.0.0.1",
            port=self._port,
            log_level="critical",
            lifespan="on",
            timeout_graceful_shutdown=2,
        )
        self._server = uvicorn.Server(config)
        disable_uvicorn_signal_handlers(self._server)
        self._serve_task = asyncio.create_task(self._server.serve(sockets=[sock]))
        while not self._server.started:
            if self._serve_task.done():
                msg = "FastMCPToolBridge failed to start."
                raise RuntimeError(msg)
            await asyncio.sleep(STARTUP_POLL_SECONDS)

    async def stop(self) -> None:
        """Release waiting MCP handlers and shut down the localhost server."""
        self.turns.cancel_pending("Py session closed.")
        if self._server is not None:
            self._server.should_exit = True
        try:
            if self._serve_task is not None:
                await asyncio.wait_for(self._serve_task, timeout=SHUTDOWN_TIMEOUT_SECONDS)
        except TimeoutError:
            if self._serve_task is not None and not self._serve_task.done():
                self._serve_task.cancel()
                await asyncio.gather(self._serve_task, return_exceptions=True)
        finally:
            if self._socket is not None:
                self._socket.close()
            self._serve_task = None
            self._socket = None
            self._server = None
            self._port = None

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.stop()
