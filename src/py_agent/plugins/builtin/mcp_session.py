"""Discover and invoke Py-managed MCP tools exclusively inside Code Mode."""

import asyncio
import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property

from pydantic_ai.toolsets import FunctionToolset
lazy from mcp.types import Tool

from py_agent.plugins.builtin.mcp_client import MAX_DISCOVERIES, Server
from py_agent.plugins.session import SessionExtension

PAGE_SIZE = 20
SUMMARY_LENGTH = 200
INLINE_SCHEMA_TOOL_LIMIT = 8
SCHEMA_DESCRIPTION_LENGTH = 120
MAX_INLINE_SCHEMA_CHARS = 4096
MAX_SCHEMA_DEPTH = 12

_STRIPPED_SCHEMA_KEYS = frozenset(
    {"$schema", "$id", "$comment", "$vocabulary", "title", "examples"}
)
_SCHEMA_MAP_KEYS = frozenset(
    {"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"}
)
_SINGLE_SCHEMA_KEYS = frozenset(
    {
        "items",
        "additionalProperties",
        "additionalItems",
        "contains",
        "not",
        "if",
        "then",
        "else",
        "propertyNames",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)
_SCHEMA_LIST_KEYS = frozenset({"anyOf", "oneOf", "allOf", "prefixItems"})


class _SchemaTooDeepError(Exception):
    """Internal guard against pathologically nested tool input schemas."""


def _matches(query: str, name: str, description: str) -> bool:
    text = f"{name} {description}".casefold()
    return all(word in text for word in query.casefold().split())


def _compact_text(text: str, limit: int) -> str:
    return " ".join(text.split())[:limit]


def _summary(description: str) -> str:
    return _compact_text(description, SUMMARY_LENGTH)


def _page(offset: int) -> slice:
    if offset < 0:
        msg = "Use a nonnegative offset."
        raise ValueError(msg)
    return slice(offset, offset + PAGE_SIZE)


def _should_inline_schemas(server: Server, tool_count: int) -> bool:
    if server.config.inline_schemas is not None:
        return server.config.inline_schemas
    return tool_count <= INLINE_SCHEMA_TOOL_LIMIT


def _compact_description(value: object, *, include_descriptions: bool) -> str | None:
    if not include_descriptions or not isinstance(value, str):
        return None
    summary = _compact_text(value, SCHEMA_DESCRIPTION_LENGTH)
    return summary if len(summary) > 0 else None


def _is_empty_required(key: str, value: object) -> bool:
    return key == "required" and isinstance(value, list) and len(value) == 0


def _compact_subschema(value: object, *, include_descriptions: bool, depth: int) -> object:
    if isinstance(value, Mapping):
        return _compact_schema_node(
            value, include_descriptions=include_descriptions, depth=depth + 1
        )
    return copy.deepcopy(value)


def _compact_keyword_value(
    key: str, value: object, *, include_descriptions: bool, depth: int
) -> object:
    if key in _SCHEMA_MAP_KEYS and isinstance(value, Mapping):
        return {
            str(name): _compact_subschema(
                sub, include_descriptions=include_descriptions, depth=depth
            )
            for name, sub in value.items()
        }
    if (key in _SCHEMA_LIST_KEYS or key == "items") and isinstance(value, list):
        return [
            _compact_subschema(sub, include_descriptions=include_descriptions, depth=depth)
            for sub in value
        ]
    if key in _SINGLE_SCHEMA_KEYS:
        return _compact_subschema(value, include_descriptions=include_descriptions, depth=depth)
    return copy.deepcopy(value)


def _compact_schema_node(
    schema: Mapping[str, object], *, include_descriptions: bool, depth: int
) -> dict[str, object]:
    if depth > MAX_SCHEMA_DEPTH:
        raise _SchemaTooDeepError
    result: dict[str, object] = {}
    for raw_key, value in schema.items():
        key = str(raw_key)
        if key in _STRIPPED_SCHEMA_KEYS or _is_empty_required(key, value):
            continue
        if key == "description":
            summary = _compact_description(value, include_descriptions=include_descriptions)
            if summary is not None:
                result[key] = summary
            continue
        result[key] = _compact_keyword_value(
            key, value, include_descriptions=include_descriptions, depth=depth
        )
    return result


def _fits_budget(schema: dict[str, object]) -> bool:
    try:
        encoded = json.dumps(schema, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except TypeError, ValueError:
        return False
    return len(encoded) <= MAX_INLINE_SCHEMA_CHARS


def _compact_schema(schema: Mapping[str, object]) -> dict[str, object] | None:
    """Return a compact copy of a tool input_schema, or None if it exceeds size/depth bounds."""
    for include_descriptions in (True, False):
        try:
            compacted = _compact_schema_node(
                schema, include_descriptions=include_descriptions, depth=0
            )
        except _SchemaTooDeepError:
            return None
        if _fits_budget(compacted):
            return compacted
    return None


def _search_row(server: str, tool: Tool, *, inline: bool) -> dict[str, object]:
    row: dict[str, object] = {
        "server": server,
        "tool": tool.name,
        "description": _summary(tool.description or ""),
    }
    if inline and (schema := _compact_schema(tool.input_schema)) is not None:
        row["input_schema"] = schema
    return row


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

        Returns tools (up to 20 server/tool/description rows, plus compact input_schema
        for small or opted-in servers), total and errors by server. Advance offset to page.
        """
        page = _page(offset)
        listings, errors = await self.discover(server)
        matches: list[tuple[str, Tool, bool]] = []
        for name, tools in listings.items():
            inline = _should_inline_schemas(self.servers[name], len(tools))
            matches.extend(
                (name, tool, inline)
                for tool in tools.values()
                if _matches(query, tool.name, tool.description or "")
            )
        rows = [_search_row(name, tool, inline=inline) for name, tool, inline in matches[page]]
        return {"tools": rows, "total": len(matches), "errors": errors}

    async def mcp_describe(self, server: str, tool: str) -> dict[str, object]:
        """Get one tool's full description, input_schema and optional output_schema."""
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
