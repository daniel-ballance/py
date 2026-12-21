"""SHIM(uvicorn): Signal isolation for FastMCP bridge plus FastMCP/ACP boundary adapters.

uvicorn.Config lacks a flag to skip process-wide SIGINT/SIGTERM capture, FastMCP's Tool base
class validates arbitrary fields via Pydantic requiring an untyped coordinator slot, and
agent-client-protocol types both sides of a connection against full protocols,
including unsupported RPCs.

Remove when: review-by: 2027-06-01
"""

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager, nullcontext
from pathlib import Path
from typing import Any, cast

lazy import acp
lazy import uvicorn
lazy from fastmcp.tools import Tool, ToolResult
lazy from mcp.types import ImageContent, TextContent

type BridgedToolOutput = tuple[str, tuple[tuple[str, str], ...], bool]


def disable_uvicorn_signal_handlers(server: uvicorn.Server) -> None:
    """Prevent an in-process uvicorn.Server from replacing the host app's signal handlers."""
    cast("Any", server).capture_signals = nullcontext


def create_bridged_fastmcp_tool(
    *,
    name: str,
    description: str,
    parameters: dict[str, object],
    handler: Callable[[str, dict[str, object]], Awaitable[BridgedToolOutput]],
) -> Tool:
    """Construct a FastMCP Tool delegating to a suspended async handler.

    The handler returns text, `(media_type, base64)` images, and whether the call failed.
    """

    class _DynamicBridgedTool(Tool):
        _handler: Any = None

        async def run(self, arguments: dict[str, Any]) -> ToolResult:
            content, images, is_error = await self._handler(self.name, arguments)
            blocks: list[TextContent | ImageContent] = [TextContent(type="text", text=content)]
            blocks.extend(
                ImageContent(type="image", data=data, mime_type=media_type)
                for media_type, data in images
            )
            return ToolResult(
                content=blocks,
                meta={"is_error": True} if is_error else None,
                is_error=is_error,
            )

    tool = _DynamicBridgedTool(name=name, description=description, parameters=parameters)
    object.__setattr__(tool, "_handler", handler)
    return tool


def spawn_acp_agent_process(
    client: object,
    binary_path: Path,
    args: list[str],
    *,
    env: dict[str, str],
    cwd: str,
) -> AbstractAsyncContextManager[tuple[Any, Any]]:
    """Spawn an ACP agent subprocess with stderr discarded to prevent 64 KiB pipe deadlocks."""
    return acp.spawn_agent_process(
        cast("Any", client),
        str(binary_path),
        *args,
        env=env,
        cwd=cwd,
        transport_kwargs={"stderr": asyncio.subprocess.DEVNULL},
    )


def match_bridged_tool_name(
    raw_name: str | None,
    *,
    server_name: str,
    registered: set[str],
) -> str | None:
    """Normalize MCP tool names across ACP/Claude prefixes back to the registered Py tool name."""
    if raw_name is None or len(raw_name) == 0:
        return None
    prefixes = (
        f"mcp__{server_name}__",
        f"mcp_{server_name}_",
        f"{server_name}__",
        f"{server_name}:",
        f"{server_name}/",
    )
    for prefix in prefixes:
        if raw_name.startswith(prefix):
            stripped = raw_name.removeprefix(prefix)
            if stripped in registered:
                return stripped
    return raw_name if raw_name in registered else None


def strip_synthetic_tool_summary(
    args: dict[str, object],
    allowed_properties: set[str] | None,
) -> dict[str, object]:
    """Remove synthetic `toolSummary` injected by Antigravity unless declared by the tool schema."""
    if "toolSummary" in args and (
        allowed_properties is None or "toolSummary" not in allowed_properties
    ):
        return {k: v for k, v in args.items() if k != "toolSummary"}
    return args


def has_antigravity_auth_dir() -> bool:
    """Check whether `~/.gemini/antigravity-cli` contains local Antigravity auth state."""
    app_dir = Path.home() / ".gemini" / "antigravity-cli"
    return app_dir.is_dir() and any(app_dir.iterdir())


def acp_v1_handler(handler: object) -> acp.Agent:
    """Adapt a partial agent to the SDK, which discovers optional RPCs at runtime."""
    return cast("acp.Agent", handler)
