"""Tests for inline MCP schema discovery on small and opted-in servers."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pytest
from ag_ui.core import EventType, ToolMessage
from fastmcp import Context, FastMCP
from fastmcp.server.middleware import Middleware
from fastmcp.tools import Tool as FastMcpTool
from jsonschema.validators import validator_for
from mcp.types import ToolListChangedNotification
from pydantic import BaseModel, Field
from pydantic_ai import ModelMessage
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from py_agent.config import McpServerConfig, PySettings, load_settings
from py_agent.core.session import LocalRuntime
from py_agent.plugins import PluginRegistry, PyPlugin
from py_agent.plugins.builtin import McpPlugin
from py_agent.plugins.builtin.mcp_session import (
    INLINE_SCHEMA_TOOL_LIMIT,
    MAX_INLINE_SCHEMA_CHARS,
    MAX_SCHEMA_DEPTH,
    SCHEMA_DESCRIPTION_LENGTH,
    McpSession,
    _compact_schema,
)
from py_agent.protocol import ACTIVITY_CODE_MODE_TOOL, RunRequest


class _Meter(Middleware):
    def __init__(self) -> None:
        self.opens = self.listings = self.closes = 0

    @asynccontextmanager
    async def lifespan(self, _server):
        self.opens += 1
        try:
            yield {}
        finally:
            self.closes += 1

    async def on_list_tools(self, context, call_next):
        self.listings += 1
        return await call_next(context)


class _Fixtures(PyPlugin):
    name = "fixtures"

    def __init__(self, **factories):
        self.mcp_servers = factories


def _extension(settings: PySettings, **factories) -> McpSession:
    plugin = McpPlugin()
    session = plugin.session_extension(
        PluginRegistry([plugin, _Fixtures(**factories)]).context_for(plugin, settings)
    )
    assert session is not None
    return session


def _numbered_server(name: str, count: int, meter: _Meter | None = None) -> FastMCP:
    app = FastMCP(
        name,
        middleware=[meter] if meter is not None else [],
        lifespan=meter.lifespan if meter is not None else None,
    )
    for i in range(count):

        def _make(idx: int):
            def run_tool(value: str, mode: Literal["fast", "safe"] = "fast") -> dict[str, object]:
                """Execute numbered tool."""
                return {"tool": f"tool_{idx:02}", "value": value, "mode": mode}

            run_tool.__name__ = f"tool_{idx:02}"
            return run_tool

        app.tool(_make(i))
    return app


async def test_inline_schema_threshold_and_config_overrides(tmp_path: Path) -> None:
    meters = {
        name: _Meter() for name in ("small_8", "large_9", "opted_in", "opted_out", "filtered")
    }
    settings = PySettings(
        workspace=tmp_path,
        mcp_servers={
            "small_8": McpServerConfig(),
            "large_9": McpServerConfig(),
            "opted_in": McpServerConfig(inline_schemas=True),
            "opted_out": McpServerConfig(inline_schemas=False),
            "filtered": McpServerConfig(allowed_tools=["tool_00", "tool_01", "tool_02"]),
        },
    )
    session = _extension(
        settings,
        small_8=lambda: _numbered_server("Small8", INLINE_SCHEMA_TOOL_LIMIT, meters["small_8"]),
        large_9=lambda: _numbered_server("Large9", INLINE_SCHEMA_TOOL_LIMIT + 1, meters["large_9"]),
        opted_in=lambda: _numbered_server(
            "OptedIn", INLINE_SCHEMA_TOOL_LIMIT + 1, meters["opted_in"]
        ),
        opted_out=lambda: _numbered_server("OptedOut", 3, meters["opted_out"]),
        filtered=lambda: _numbered_server(
            "Filtered", INLINE_SCHEMA_TOOL_LIMIT + 4, meters["filtered"]
        ),
    )
    try:
        assert len(await session.mcp_servers()) == 5
        assert all(m.opens == 0 for m in meters.values())

        small = await session.mcp_search(server="small_8")
        assert small["total"] == INLINE_SCHEMA_TOOL_LIMIT
        assert isinstance(small["tools"], list)
        assert all("input_schema" in row for row in small["tools"])
        assert meters["small_8"].opens == 1
        assert meters["large_9"].opens == 0
        assert meters["opted_in"].opens == 0

        large = await session.mcp_search(server="large_9")
        assert large["total"] == INLINE_SCHEMA_TOOL_LIMIT + 1
        assert isinstance(large["tools"], list)
        assert all("input_schema" not in row for row in large["tools"])

        opted_in = await session.mcp_search(server="opted_in")
        assert opted_in["total"] == INLINE_SCHEMA_TOOL_LIMIT + 1
        assert isinstance(opted_in["tools"], list)
        assert all("input_schema" in row for row in opted_in["tools"])

        opted_out = await session.mcp_search(server="opted_out")
        assert opted_out["total"] == 3
        assert isinstance(opted_out["tools"], list)
        assert all("input_schema" not in row for row in opted_out["tools"])

        filtered = await session.mcp_search(server="filtered")
        assert filtered["total"] == 3
        assert isinstance(filtered["tools"], list)
        assert all("input_schema" in row for row in filtered["tools"])

        mixed = await session.mcp_search(query="tool_00")
        assert isinstance(mixed["tools"], list)
        by_server = {row["server"]: row for row in mixed["tools"]}
        assert "input_schema" in by_server["small_8"]
        assert "input_schema" not in by_server["large_9"]
        assert "input_schema" in by_server["opted_in"]
        assert "input_schema" not in by_server["opted_out"]
        assert "input_schema" in by_server["filtered"]
    finally:
        await session.close()


def test_mcp_server_config_inline_schemas_validation_and_toml(tmp_path: Path) -> None:
    for invalid in ({"inline_schemas": "yes"}, {"inline_schemas": 1}, {"inline_schemas": 0}):
        with pytest.raises(ValueError, match="McpServerConfig"):
            McpServerConfig.model_validate(invalid)

    global_cfg = tmp_path / "global.toml"
    global_cfg.write_text(
        '[mcp_servers.host]\nurl = "https://global.example/mcp"\nheaders = {Auth = "secret"}\n'
        "[mcp_servers.big]\ncommand = 'demo'\ninline_schemas = false\n",
        encoding="utf-8",
    )
    (tmp_path / ".py").mkdir()
    (tmp_path / ".py/config.toml").write_text(
        "[mcp_servers.host]\ninline_schemas = true\n",
        encoding="utf-8",
    )
    servers = load_settings(
        project_trusted=True, workspace=tmp_path, global_config=global_cfg
    ).mcp_servers
    assert servers["host"].inline_schemas is True
    assert servers["host"].headers == {"Auth": "secret"}
    assert servers["big"].inline_schemas is False


def test_compact_schema_preserves_structure_and_bounds_size() -> None:
    raw_schema: dict[str, object] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://example.invalid/schema",
        "$comment": "internal comment",
        "title": "DelegateTask",
        "examples": [{"title": "demo"}],
        "type": "object",
        "description": "  Multi-line\n\tdescription  " + ("x" * 200),
        "required": ["title"],
        "additionalProperties": False,
        "properties": {
            "title": {
                "title": "Title",
                "type": "string",
                "description": "   Short   label  ",
                "examples": ["Run tests"],
            },
            "examples": {
                "title": "Examples",
                "type": "array",
                "items": {"type": "string", "title": "ExampleItem"},
                "description": "   \n  ",
            },
            "tuple_field": {
                "type": "array",
                "items": [
                    {"type": "string", "title": "First"},
                    {"type": "integer", "title": "Second"},
                ],
            },
            "config": {
                "type": "object",
                "default": {"title": "Keep verbatim", "description": "  keep   spaces  "},
                "required": [],
            },
            "target": {"$ref": "#/$defs/Target"},
            "choice": {
                "anyOf": [
                    {"type": "string", "title": "Str"},
                    {"type": "null"},
                ]
            },
        },
        "$defs": {
            "Target": {
                "title": "Target",
                "type": "object",
                "properties": {"model": {"type": "string", "title": "Model"}},
                "required": ["model"],
            }
        },
    }
    snapshot = json.dumps(raw_schema, sort_keys=True)
    compacted = _compact_schema(raw_schema)
    assert compacted is not None
    assert json.dumps(raw_schema, sort_keys=True) == snapshot
    for stripped in ("$comment", "title", "examples"):
        assert stripped not in compacted
    assert compacted["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert compacted["$id"] == "https://example.invalid/schema"
    assert isinstance(compacted["description"], str)
    assert len(compacted["description"]) == SCHEMA_DESCRIPTION_LENGTH
    assert compacted["description"].startswith("Multi-line description ")

    props = compacted["properties"]
    assert isinstance(props, dict)
    assert props["title"] == {"type": "string", "description": "Short label"}
    assert props["examples"] == {"type": "array", "items": {"type": "string"}}
    assert props["tuple_field"] == {
        "type": "array",
        "items": [{"type": "string"}, {"type": "integer"}],
    }
    assert props["config"] == {
        "type": "object",
        "default": {"title": "Keep verbatim", "description": "  keep   spaces  "},
    }
    assert props["choice"] == {"anyOf": [{"type": "string"}, {"type": "null"}]}
    assert compacted["$defs"] == {
        "Target": {
            "type": "object",
            "properties": {"model": {"type": "string"}},
            "required": ["model"],
        }
    }

    verbose_props = {
        f"field_{i:02}": {"type": "string", "description": "d" * SCHEMA_DESCRIPTION_LENGTH}
        for i in range(40)
    }
    stripped_desc = _compact_schema({"type": "object", "properties": verbose_props})
    assert stripped_desc is not None
    assert len(json.dumps(stripped_desc, separators=(",", ":"))) <= MAX_INLINE_SCHEMA_CHARS
    stripped_props = stripped_desc["properties"]
    assert isinstance(stripped_props, dict)
    assert all("description" not in v for v in stripped_props.values())

    huge_schema: dict[str, object] = {
        "type": "object",
        "properties": {f"very_long_property_name_{i:04}": {"type": "string"} for i in range(250)},
    }
    assert _compact_schema(huge_schema) is None
    deep: dict[str, object] = {"type": "string"}
    for _ in range(MAX_SCHEMA_DEPTH + 2):
        deep = {"type": "object", "properties": {"child": deep}}
    assert _compact_schema(deep) is None
    assert _compact_schema({"type": "number", "default": float("nan")}) is None


async def test_compact_schema_preserves_id_refs_and_draft7_dialect(tmp_path: Path) -> None:
    id_ref_schema: dict[str, object] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://example.invalid/root",
        "title": "RootSchema",
        "type": "object",
        "properties": {"item": {"$ref": "id"}},
        "required": ["item"],
        "$defs": {
            "Item": {
                "$id": "id",
                "title": "Item",
                "type": "string",
            }
        },
    }
    draft7_tuple_schema: dict[str, object] = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "PairInput",
        "type": "object",
        "properties": {
            "pair": {
                "type": "array",
                "items": [
                    {"type": "string", "title": "First"},
                    {"type": "integer", "title": "Second"},
                ],
            }
        },
        "required": ["pair"],
    }

    class RawTools(Middleware):
        async def on_list_tools(self, context, call_next):
            _ = context, call_next
            return [
                FastMcpTool(name="with_id_ref", parameters=id_ref_schema),
                FastMcpTool(name="with_draft7_tuple", parameters=draft7_tuple_schema),
            ]

    app = FastMCP("Dialect", middleware=[RawTools()])
    session = _extension(
        PySettings(workspace=tmp_path, mcp_servers={"dialect": McpServerConfig()}),
        dialect=lambda: app,
    )
    try:
        search = await session.mcp_search(server="dialect")
        assert isinstance(search["tools"], list)
        by_tool = {row["tool"]: row["input_schema"] for row in search["tools"]}

        compact_id = by_tool["with_id_ref"]
        assert compact_id["$id"] == "https://example.invalid/root"
        assert compact_id["$defs"]["Item"] == {"$id": "id", "type": "string"}
        assert "title" not in compact_id
        id_validator = validator_for(compact_id)(compact_id)
        id_validator.validate({"item": "ok"})
        assert not id_validator.is_valid({"item": 123})

        compact_tuple = by_tool["with_draft7_tuple"]
        assert compact_tuple["$schema"] == "http://json-schema.org/draft-07/schema#"
        assert "title" not in compact_tuple
        tuple_validator_cls = validator_for(compact_tuple)
        tuple_validator_cls.check_schema(compact_tuple)
        tuple_validator = tuple_validator_cls(compact_tuple)
        tuple_validator.validate({"pair": ["a", 1]})
        assert not tuple_validator.is_valid({"pair": [1, "a"]})
    finally:
        await session.close()


async def test_inline_schema_immutability_and_oversized_fallback(tmp_path: Path) -> None:
    huge_schema: dict[str, object] = {
        "type": "object",
        "properties": {f"very_long_property_name_{i:04}": {"type": "string"} for i in range(250)},
    }

    class RichTarget(BaseModel):
        model: str = Field(description="Model   name\nto run")

    app = FastMCP("Rich")

    @app.tool
    def run_rich(title: str, target: RichTarget) -> dict[str, object]:
        """Run with nested model."""
        return {"title": title, "model": target.model}

    @app.tool
    def huge_tool(payload: dict[str, str]) -> str:
        """Tool with an oversized schema."""
        return str(len(payload))

    huge_registered = await app.get_tool("huge_tool")
    assert huge_registered is not None
    huge_registered.parameters = huge_schema

    session = _extension(
        PySettings(workspace=tmp_path, mcp_servers={"rich": McpServerConfig()}),
        rich=lambda: app,
    )
    try:
        search_one = await session.mcp_search(server="rich")
        assert isinstance(search_one["tools"], list)
        by_tool = {row["tool"]: row for row in search_one["tools"]}
        assert "title" in by_tool["run_rich"]["input_schema"]["properties"]
        assert "input_schema" not in by_tool["huge_tool"]
        by_tool["run_rich"]["input_schema"]["properties"]["injected"] = {"type": "boolean"}

        search_two = await session.mcp_search(server="rich", query="run_rich")
        assert isinstance(search_two["tools"], list)
        compact_props = search_two["tools"][0]["input_schema"]["properties"]
        assert "injected" not in compact_props
        assert compact_props["target"]["properties"]["model"]["description"] == "Model name to run"

        described = await session.mcp_describe("rich", "run_rich")
        described_schema = described["input_schema"]
        assert isinstance(described_schema, dict)
        described_props = described_schema["properties"]
        assert isinstance(described_props, dict)
        assert "injected" not in described_props
        assert (
            described_props["target"]["properties"]["model"]["description"]
            == "Model   name\nto run"
        )

        huge_described = await session.mcp_describe("rich", "huge_tool")
        assert huge_described["input_schema"] == huge_schema
    finally:
        await session.close()


_INLINE_TURN1_CODE = """host_hits = await mcp_search(server="host")
delegate_row = [r for r in host_hits["tools"] if r["tool"] == "delegate"][0]
req = delegate_row["input_schema"]["required"]
ok = await mcp_call(server="host", tool="delegate", arguments={req[0]: "T", req[1]: "work"})
err_text = ""
try:
    await mcp_call(server="host", tool="delegate", arguments={"limit": 5})
except Exception as exc:
    err_text = str(exc)
cat_hits = await mcp_search(server="catalog", query="tool_01")
cat_has_inline = "input_schema" in cat_hits["tools"][0]
cat_desc = await mcp_describe(server="catalog", tool="tool_01")
cat_res = await mcp_call(
    server="catalog",
    tool="tool_01",
    arguments={cat_desc["input_schema"]["required"][0]: "v1"},
)
[ok, bool(err_text), cat_has_inline, cat_res["value"]]"""

_INLINE_TURN2_CODE = """hits = await mcp_search(server="host", query="ping")
has_schema = "input_schema" in hits["tools"][0]
res = await mcp_call(server="host", tool="ping")
[has_schema, res]"""


def _host_server(meter: _Meter) -> FastMCP:
    app = FastMCP("Host", middleware=[meter], lifespan=meter.lifespan)

    @app.tool
    def delegate(
        title: str,
        task: str,
        mode: Literal["async", "wait"] = "async",
    ) -> dict[str, str]:
        """Delegate a task."""
        return {"title": title, "task": task, "mode": mode}

    @app.tool
    def ping() -> str:
        """Check readiness."""
        return "pong"

    return app


async def test_inline_discovery_direct_mcp_call_errors_and_cache_stability(tmp_path: Path) -> None:
    host_meter, catalog_meter, unused_meter = _Meter(), _Meter(), _Meter()
    plugins = PluginRegistry(
        [
            McpPlugin(),
            _Fixtures(
                host=lambda: _host_server(host_meter),
                catalog=lambda: _numbered_server("Catalog", 10, catalog_meter),
                unused=lambda: _numbered_server("Unused", 2, unused_meter),
            ),
        ]
    )
    settings = PySettings(
        workspace=tmp_path,
        mcp_servers={
            "host": McpServerConfig(description="Small host tools"),
            "catalog": McpServerConfig(description="Large tool catalog"),
            "unused": McpServerConfig(description="Never touched", inline_schemas=True),
        },
    )

    seen_instructions: list[str] = []
    seen_tools: list[list[str]] = []
    tool_results: list[object] = []
    scripts = iter([_INLINE_TURN1_CODE, _INLINE_TURN2_CODE])

    async def model_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        instructions = str(info.instructions)
        tool_names = [t.name for t in info.function_tools]
        seen_instructions.append(instructions)
        seen_tools.append(tool_names)
        assert tool_names == ["run_code"]
        assert instructions.count("async def mcp_") == 4
        for leaked in ("delegate", "tool_01", "Small host tools", "Never touched"):
            assert leaked not in instructions

        last = messages[-1].parts[0]
        if isinstance(last, ToolReturnPart):
            tool_results.append(last.content)
            yield f"result={json.dumps(last.content)}"
        else:
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": next(scripts)}))}

    async with LocalRuntime(
        settings, plugins=plugins, model=FunctionModel(stream_function=model_fn)
    ) as runtime:
        assert (host_meter.opens, catalog_meter.opens, unused_meter.opens) == (0, 0, 0)
        for prompt in ("Turn 1", "Turn 2"):
            events = [e async for e in runtime.run_stream(RunRequest(thread_id="t", prompt=prompt))]
            assert events[-1].type == EventType.RUN_FINISHED, events[-1]

        assert tool_results == [
            [{"title": "T", "task": "work", "mode": "async"}, True, False, "v1"],
            [True, "pong"],
        ]
        snapshot = await runtime.load_messages_snapshot("t")
        tool_msgs = [m for m in snapshot.messages if isinstance(m, ToolMessage)]
        turn1_labels = (tool_msgs[0].metadata or {})[ACTIVITY_CODE_MODE_TOOL]
        assert any("MCP call host.delegate" in label for label in turn1_labels)
        assert not any("MCP describe host." in label for label in turn1_labels)
        assert any("MCP describe catalog.tool_01" in label for label in turn1_labels)
        assert any("MCP call catalog.tool_01" in label for label in turn1_labels)
        assert len(seen_instructions) == 4
        assert len(set(seen_instructions)) == 1
        assert all(tools == ["run_code"] for tools in seen_tools)
        assert (host_meter.opens, host_meter.listings) == (1, 1)
        assert (catalog_meter.opens, catalog_meter.listings) == (1, 1)
        assert unused_meter.opens == 0
    assert (host_meter.closes, catalog_meter.closes, unused_meter.closes) == (1, 1, 0)


async def test_dynamic_tool_list_crossing_inline_threshold(tmp_path: Path) -> None:
    def make_dynamic() -> FastMCP:
        server = FastMCP("Dynamic")
        for i in range(INLINE_SCHEMA_TOOL_LIMIT - 1):

            def _make(idx: int):
                def item(arg: str) -> str:
                    return f"{idx}:{arg}"

                item.__name__ = f"item_{idx:02}"
                return item

            server.tool(_make(i))

        @server.tool
        async def grow(ctx: Context) -> str:
            @server.tool
            def overflow(extra: int) -> int:
                return extra

            await ctx.send_notification(ToolListChangedNotification())
            return "grown"

        return server

    auto_server = make_dynamic()
    opt_in_server = make_dynamic()
    settings = PySettings(
        workspace=tmp_path,
        mcp_servers={
            "auto": McpServerConfig(),
            "opt_in": McpServerConfig(inline_schemas=True),
        },
    )
    session = _extension(settings, auto=lambda: auto_server, opt_in=lambda: opt_in_server)
    try:
        toolset_before = session.get_toolset()
        auto_before = await session.mcp_search(server="auto")
        assert auto_before["total"] == INLINE_SCHEMA_TOOL_LIMIT
        assert isinstance(auto_before["tools"], list)
        assert all("input_schema" in row for row in auto_before["tools"])

        assert await session.mcp_call("auto", "grow") == "grown"
        auto_after = await session.mcp_search(server="auto")
        assert auto_after["total"] == INLINE_SCHEMA_TOOL_LIMIT + 1
        assert isinstance(auto_after["tools"], list)
        assert all("input_schema" not in row for row in auto_after["tools"])

        assert await session.mcp_call("opt_in", "grow") == "grown"
        opt_in_after = await session.mcp_search(server="opt_in")
        assert opt_in_after["total"] == INLINE_SCHEMA_TOOL_LIMIT + 1
        assert isinstance(opt_in_after["tools"], list)
        assert all("input_schema" in row for row in opt_in_after["tools"])
        assert session.get_toolset() is toolset_before
    finally:
        await session.close()
