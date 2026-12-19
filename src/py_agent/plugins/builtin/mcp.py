"""Py-owned MCP connections, Code Mode activity and the /mcp inspector."""

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING

from py_agent.plugins.contracts import PluginContext, PyPlugin
from py_agent.protocol import PanelSpec, PanelView
lazy from py_agent.plugins.builtin.mcp_client import Server
lazy from py_agent.plugins.builtin.mcp_session import McpSession

if TYPE_CHECKING:
    from mcp.types import Tool


def _header(name: str, args: Mapping[str, object]) -> str:
    target = ".".join(str(args[key]) for key in ("server", "tool") if args.get(key))
    parts = ("MCP", name.removeprefix("mcp_"), target, str(args.get("query") or ""))
    return " ".join(" ".join(parts).split())[:100]


def _details(name: str, tools: dict[str, Tool]) -> str:
    lines = [f"{name} · Tools ({len(tools)})"]
    for tool in tools.values():
        lines.extend(("", tool.name, tool.description or "", "Input"))
        lines.append(json.dumps(tool.input_schema, indent=2))
        if tool.output_schema is not None:
            lines.append("Output")
            lines.append(json.dumps(tool.output_schema, indent=2))
    return "\n".join(lines)


class McpPlugin(PyPlugin):
    name = "mcp"
    description = "Discover and call configured MCP tools inside Code Mode."
    panel = PanelSpec(
        command="mcp",
        description="Inspect MCP servers, /mcp <server> or /mcp refresh [server].",
        events="mcp.",
    )

    def session_extension(self, ctx: PluginContext) -> McpSession | None:
        if not ctx.settings.mcp_servers:
            return None
        factories = ctx.mcp_factories()
        try:
            servers = {
                name: Server(name, config, ctx.workspace, factories.get(name))
                for name, config in sorted(ctx.settings.mcp_servers.items())
            }
        except ImportError as exc:
            msg = "Install the mcp extra or run `uv run --extra mcp py` to use MCP servers."
            raise ValueError(msg) from exc
        if ctx.agent is not None:
            for name in ("mcp_servers", "mcp_search", "mcp_describe", "mcp_call"):
                ctx.agent.tool_summaries[name] = _header
        return McpSession(servers=servers)

    async def session_panel(self, ctx: PluginContext, thread_id: str, argument: str) -> PanelView:
        _ = thread_id
        if ctx.session is None or not isinstance(ctx.session, McpSession):
            return PanelView(notice="No MCP servers configured.")
        session = ctx.session
        match argument.split():
            case ["refresh"]:
                await session.discover(None, refresh=True)
            case ["refresh", name]:
                await session.discover(name, refresh=True)
            case [name] | ["show", name]:
                server = session.server(name)
                return PanelView(detail=_details(name, await server.discover()))
            case [_, *_]:
                msg = "Usage: /mcp [server] or /mcp refresh [server]"
                raise ValueError(msg)
        rows = [
            f"{name} · {server.status}  {server.config.description}".rstrip()
            for name, server in session.servers.items()
        ]
        return PanelView(notice="\n".join(rows))
