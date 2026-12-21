"""Discover and invoke Py-managed MCP tools exclusively inside Code Mode."""

import asyncio
from dataclasses import dataclass, field
from functools import cached_property

from pydantic_ai.toolsets import FunctionToolset
lazy from mcp.types import Tool

from py_agent.plugins.builtin.mcp_client import MAX_DISCOVERIES, Server
from py_agent.plugins.session import SessionExtension

PAGE_SIZE = 20
SUMMARY_LENGTH = 200


def _matches(query: str, name: str, description: str) -> bool:
    text = f"{name} {description}".casefold()
    return all(word in text for word in query.casefold().split())


def _summary(description: str) -> str:
    return " ".join(description.split())[:SUMMARY_LENGTH]


def _page(offset: int) -> slice:
    if offset < 0:
        msg = "Use a nonnegative offset."
        raise ValueError(msg)
    return slice(offset, offset + PAGE_SIZE)


@dataclass(kw_only=True)
class McpSession(SessionExtension):
    servers: dict[str, Server]
    _slots: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(MAX_DISCOVERIES))

    async def close(self) -> None:
        await asyncio.gather(*(server.close() for server in self.servers.values()))

    @cached_property
    def _toolset(self) -> FunctionToolset[None]:
        return FunctionToolset(
            [self.mcp_servers, self.mcp_search, self.mcp_describe, self.mcp_call], id="py_mcp"
        )

    def get_toolset(self) -> FunctionToolset[None]:
        """Build the tool schemas once: every run asks for the toolset."""
        return self._toolset

    def server(self, name: str) -> Server:
        if name not in self.servers:
            msg = f"Unknown MCP server: {name}. Use mcp_servers() to list configured servers."
            raise LookupError(msg)
        return self.servers[name]

    async def discover(
        self, name: str | None, *, refresh: bool = False
    ) -> tuple[dict[str, dict[str, Tool]], dict[str, str]]:
        targets = [self.server(name)] if name is not None else list(self.servers.values())
        errors: dict[str, str] = {}

        async def fetch(server: Server) -> dict[str, Tool]:
            async with self._slots:
                try:
                    return await server.discover(refresh=refresh)
                except (LookupError, RuntimeError) as exc:
                    errors[server.name] = str(exc).removeprefix(f"{server.name}: ")
                    return {}

        results = await asyncio.gather(*(fetch(target) for target in targets))
        return dict(zip((s.name for s in targets), results, strict=True)), errors

    async def mcp_servers(self, query: str = "", offset: int = 0) -> list[dict[str, str]]:
        """Find up to 20 server/description pairs by keyword without connecting."""
        page = _page(offset)
        return [
            {"server": name, "description": _summary(s.config.description)}
            for name, s in self.servers.items()
            if _matches(query, name, s.config.description)
        ][page]

    async def mcp_search(
        self, query: str = "", server: str | None = None, offset: int = 0
    ) -> dict[str, object]:
        """Search tool names and descriptions on one or all servers.

        Returns tools (up to 20 server/tool/description rows), total and errors by server.
        Advance offset to page.
        """
        page = _page(offset)
        listings, errors = await self.discover(server)
        matches = [
            {"server": name, "tool": tool.name, "description": _summary(tool.description or "")}
            for name, tools in listings.items()
            for tool in tools.values()
            if _matches(query, tool.name, tool.description or "")
        ]
        return {"tools": matches[page], "total": len(matches), "errors": errors}

    async def mcp_describe(self, server: str, tool: str) -> dict[str, object]:
        """Get one tool's description, input_schema and optional output_schema."""
        selected = (await self.server(server).discover()).get(tool)
        if selected is None:
            msg = f"Unknown or unavailable tool: {server}.{tool}"
            raise LookupError(msg)
        return {
            "description": selected.description,
            "input_schema": selected.input_schema,
            "output_schema": selected.output_schema,
        }

    async def mcp_call(
        self, server: str, tool: str, arguments: dict[str, object] | None = None
    ) -> object:
        """Invoke one MCP tool with its named arguments. Use the result directly in Python."""
        return await self.server(server).call(tool, arguments or {})
