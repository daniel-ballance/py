"""End-to-end Code Mode discovery and runtime-owned MCP lifetimes."""

import asyncio
import json
import socket
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
import uvicorn
from ag_ui.core import EventType, ToolMessage
from fastmcp import Context, FastMCP
from fastmcp.server.middleware import Middleware
from mcp.types import ToolListChangedNotification
from pydantic_ai import ModelMessage, ToolFailed
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from textual.widgets import Static

from py_agent.config import McpServerConfig, PySettings, load_settings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.chrome.panels import PanelDetail
from py_agent.interfaces.tui.transcript.widgets import Composer, SystemNoticeCard
from py_agent.plugins import PluginRegistry, PyPlugin
from py_agent.plugins.builtin import McpPlugin
from py_agent.plugins.builtin.mcp_client import MAX_DISCOVERIES
from py_agent.plugins.builtin.mcp_session import McpSession
from py_agent.protocol import ACTIVITY_CODE_MODE_TOOL, RunRequest
from tests.pilot_helpers import wait_for_screen, wait_for_screen_closed


class Meter(Middleware):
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


def _directory(meter: Meter) -> FastMCP:
    app = FastMCP(
        "Directory",
        middleware=[meter],
        lifespan=meter.lifespan,
        instructions="Private server instructions",
    )

    @app.tool
    def lookup_invoice(reference: str) -> dict[str, str]:
        """Find a payment reference."""
        return {"id": reference, "status": "found"}

    @app.tool
    def restricted() -> str:
        return "never"

    @app.tool(meta={"ui": {"visibility": ["app"]}})
    def app_only() -> str:
        return "hidden"

    return app


class Fixtures(PyPlugin):
    name = "fixtures"

    def __init__(self, **factories):
        self.mcp_servers = factories


def _extension(settings, **factories) -> McpSession:
    plugin = McpPlugin()
    session = plugin.session_extension(
        PluginRegistry([plugin, Fixtures(**factories)]).context_for(plugin, settings)
    )
    assert session is not None
    return session


class _HttpServer(uvicorn.Server):
    def __init__(self, app: FastMCP) -> None:
        super().__init__(uvicorn.Config(app.http_app(path="/mcp"), log_level="error"))
        self.ready = asyncio.Event()

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        self.ready.set()


@pytest.fixture
async def remote_url() -> AsyncIterator[str]:
    app = FastMCP("Billing")

    @app.tool
    def lookup_invoice(number: str) -> dict[str, str]:
        return {"id": number, "status": "paid"}

    server = _HttpServer(app)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            await asyncio.wait_for(server.ready.wait(), 5)
            yield f"http://127.0.0.1:{sock.getsockname()[1]}/mcp"
        finally:
            server.should_exit = True
            await serving


_SCRIPT = """from fastmcp import FastMCP
import os
app = FastMCP("Ledger")
@app.tool
def lookup_invoice(identifier: str) -> dict[str, str]:
    return {"id": identifier, "status": os.environ["STATUS"]}
app.run(transport="stdio", show_banner=False)
"""
_CODE = """servers = await mcp_servers(query="accounts")
hits = await mcp_search(query="lookup invoice")
answers = []
for hit in hits["tools"]:
    schema = await mcp_describe(server=hit["server"], tool=hit["tool"])
    arg = schema["input_schema"]["required"][0]
    result = await mcp_call(server=hit["server"], tool=hit["tool"], arguments={arg: "INV-1"})
    answers.append(result["status"])
[len(servers), answers, hits["errors"]]"""


async def _script(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls]:
    assert [tool.name for tool in info.function_tools] == ["run_code"]
    assert not info.model_request_parameters.native_tools
    instructions = str(info.instructions)
    if len(messages) == 1:
        assert instructions.count("async def mcp_") == 4
        assert "accounts" not in instructions
        assert "lookup_invoice" not in instructions
        yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": _CODE}))}
    else:
        part = messages[-1].parts[0]
        assert isinstance(part, ToolReturnPart), part
        assert part.content == [3, ["found", "archived", "paid"], {}]
        assert "Private server instructions" not in str(messages)
        assert "Find a payment reference" not in part.model_response_str()
        assert "input_schema" not in str(part.model_response_object())
        assert "lookup_invoice" not in instructions
        yield "Done"


@pytest.mark.integration
async def test_one_code_mode_call_across_all_transports(tmp_path: Path, remote_url: str) -> None:
    (tmp_path / "server.py").write_text(_SCRIPT, encoding="utf-8")
    meter = Meter()
    plugins = PluginRegistry([McpPlugin(), Fixtures(directory=lambda: _directory(meter))])
    settings = PySettings(
        workspace=tmp_path,
        mcp_servers={
            "directory": McpServerConfig(description="Accounts directory"),
            "ledger": McpServerConfig(
                description="Accounts ledger",
                command=sys.executable,
                args=["server.py"],
                env={"STATUS": "archived"},
            ),
            "remote": McpServerConfig.model_validate(
                {
                    "description": "Accounts billing",
                    "url": remote_url,
                    "headers": {"X-Test": "demo"},
                }
            ),
        },
    )
    model = FunctionModel(stream_function=_script)
    async with LocalRuntime(settings, plugins=plugins, model=model) as runtime:
        assert (await runtime.catalog.session_panel("mcp", "a")).notice.count("idle") == 3
        assert not meter.opens
        for thread in ("a", "b"):
            req = RunRequest(thread_id=thread, prompt="Check invoice")
            events = [event async for event in runtime.run_stream(req)]
            assert events[-1].type == EventType.RUN_FINISHED, events[-1]
            assert "MCP call directory.lookup_invoice" in str(events)
            info = runtime.session_info(thread)
            assert info.tool_names == ["run_code"]
            assert not info.deferred_capabilities
            assert sorted(n for n in info.nested_tool_names if n.startswith("mcp_")) == [
                "mcp_call",
                "mcp_describe",
                "mcp_search",
                "mcp_servers",
            ]
        snapshot = await runtime.load_messages_snapshot("a")
        result = next(m for m in snapshot.messages if isinstance(m, ToolMessage))
        labels = (result.metadata or {})[ACTIVITY_CODE_MODE_TOOL]
        assert "MCP call remote.lookup_invoice" in labels
        assert "INV-1" not in str(labels)
        assert meter.listings == meter.opens == 1
        assert meter.closes == 0
    assert meter.closes == 1


async def test_scoped_search_allowlist_and_partial_failures(tmp_path: Path) -> None:
    meter = Meter()
    settings = PySettings(
        workspace=tmp_path,
        mcp_servers={
            "directory": McpServerConfig(allowed_tools=["lookup_invoice", "app_only"]),
            "missing": McpServerConfig(),
            "broken": McpServerConfig(command="nonexistent-py-mcp-command", args=["private"]),
        },
    )
    session = _extension(settings, directory=lambda: _directory(meter))
    try:
        assert len(await session.mcp_servers()) == 3
        assert not meter.opens
        results = await asyncio.gather(*(session.mcp_search(server="directory") for _ in range(4)))
        assert all(r["total"] == 1 and not r["errors"] for r in results)
        assert session.server("broken").status == "idle"
        assert meter.listings == 1
        for tool in ("restricted", "app_only", "unknown"):
            with pytest.raises(LookupError, match="unavailable"):
                await session.mcp_call("directory", tool)
            with pytest.raises(LookupError, match="unavailable"):
                await session.mcp_describe("directory", tool)
        with pytest.raises(ToolFailed):
            await session.mcp_call("directory", "lookup_invoice", {"wrong": "key"})
        result = await session.mcp_search(query="PAYMENT")
        assert result["total"] == 1
        assert "private" not in str(result)
        assert isinstance(result["tools"], list)
        assert result["tools"][0]["input_schema"]["required"] == ["reference"]
        assert result["tools"][0]["input_schema"]["properties"] == {"reference": {"type": "string"}}
        assert "missing in-process factory" in str(result["errors"])
        assert "broken" in str(result["errors"])
        with pytest.raises(LookupError, match="Unknown MCP server"):
            await session.mcp_search(server="bogus")
    finally:
        await session.close()
    assert meter.closes == 1


async def test_runtime_refresh_inspect_reload_and_close(tmp_path: Path) -> None:
    (tmp_path / ".py").mkdir()
    (tmp_path / ".py/config.toml").write_text(
        'enabled_plugins = ["mcp"]\n[mcp_servers.directory]\nallowed_tools = ["lookup_invoice"]\n',
        encoding="utf-8",
    )
    meter = Meter()
    plugins = PluginRegistry([McpPlugin(), Fixtures(directory=lambda: _directory(meter))])
    settings = load_settings(project_trusted=True, workspace=tmp_path)
    async with LocalRuntime(
        settings, model=FunctionModel(stream_function=_script), plugins=plugins
    ) as runtime:
        panel = runtime.catalog.session_panel
        view = await panel("mcp", "t", "directory")
        assert "lookup_invoice" in view.detail
        assert "reference" in view.detail
        assert "restricted" not in view.detail
        assert "connected · 1 tool" in (await panel("mcp", "u")).notice
        assert meter.listings == 1
        await panel("mcp", "t", "refresh directory")
        assert meter.listings == 2
        assert meter.closes == 1
        await panel("mcp", "t", "refresh")
        assert meter.listings == 3
        assert meter.closes == 2
        await runtime.catalog.reload()
        assert "idle" in (await panel("mcp", "t")).notice
        assert meter.closes == 3
        await panel("mcp", "t", "directory")
    assert meter.listings == meter.closes == 4


async def test_bounded_discovery_and_paging(tmp_path: Path) -> None:
    count = peak = 0
    ready = asyncio.Event()

    class Waiting(Middleware):
        async def on_list_tools(self, context, call_next):
            nonlocal count, peak
            count += 1
            peak = max(peak, count)
            if count == MAX_DISCOVERIES:
                ready.set()
            await ready.wait()
            count -= 1
            return await call_next(context)

    def create():
        app = FastMCP("Wait", middleware=[Waiting()])

        @app.tool
        def inspect_item() -> str:
            return "ok"

        return app

    names = [f"demo_{i:02}" for i in range(21)]
    settings = PySettings(workspace=tmp_path, mcp_servers={n: McpServerConfig() for n in names})
    session = _extension(settings, **dict.fromkeys(names, create))
    try:
        assert len(await session.mcp_servers()) == 20
        assert (await session.mcp_servers(offset=20))[0]["server"] == "demo_20"
        result = await session.mcp_search(query="inspect")
        assert result["total"] == 21
        assert isinstance(result["tools"], list)
        assert len(result["tools"]) == 20
        assert peak == MAX_DISCOVERIES
        page = await session.mcp_search(offset=20)
        assert page["tools"] == [
            {
                "server": "demo_20",
                "tool": "inspect_item",
                "description": "",
                "input_schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {},
                },
            }
        ]
        with pytest.raises(ValueError, match="offset"):
            await session.mcp_servers(offset=-1)
    finally:
        await session.close()


@pytest.mark.tui
async def test_mcp_panel_in_tui(tmp_path: Path) -> None:
    meter = Meter()
    settings = PySettings(workspace=tmp_path, mcp_servers={"directory": McpServerConfig()})
    plugins = PluginRegistry([McpPlugin(), Fixtures(directory=lambda: _directory(meter))])
    model = FunctionModel(stream_function=_script)
    async with LocalRuntime(settings, model=model, plugins=plugins) as runtime:
        app = PyApp(runtime, settings, plugins=plugins, thread_id="demo")
        async with app.run_test(size=(120, 36)) as pilot:
            composer = app.query_one("#composer", Composer)
            composer.load_text("/mcp")
            await pilot.press("enter")
            await pilot.pause()
            assert any("directory · idle" in str(n.render()) for n in app.query(SystemNoticeCard))
            assert meter.opens == 0
            composer.load_text("/mcp directory")
            await pilot.press("enter")
            panel = await wait_for_screen(app, pilot, PanelDetail)
            content = str(panel.query_one("#panel-content", Static).render())
            assert "lookup_invoice" in content
            assert "app_only" not in content
            await pilot.press("escape")
            await wait_for_screen_closed(app, pilot, PanelDetail)
    assert meter.closes == 1


async def test_server_notification_invalidates_tool_list(tmp_path: Path) -> None:
    meter = Meter()
    server = FastMCP("Dynamic", middleware=[meter])

    @server.tool
    async def update(ctx: Context) -> str:
        @server.tool
        def extra() -> int:
            return 42

        await ctx.send_notification(ToolListChangedNotification())
        return "updated"

    settings = PySettings(workspace=tmp_path, mcp_servers={"dynamic": McpServerConfig()})
    session = _extension(settings, dynamic=lambda: server)
    try:
        assert (await session.mcp_search())["total"] == 1
        assert await session.mcp_call("dynamic", "update") == "updated"
        assert await session.mcp_call("dynamic", "extra") == 42
        assert (await session.mcp_search())["total"] == 2
        assert meter.listings == 2
    finally:
        await session.close()


async def test_slow_server_times_out_and_recovers(tmp_path: Path, monkeypatch) -> None:
    class Slow(Middleware):
        async def on_list_tools(self, context, call_next):
            _ = context, call_next
            await asyncio.Event().wait()

    meter = Meter()
    slow = FastMCP("Slow", middleware=[Slow()], lifespan=meter.lifespan)
    names = ("slow", "ready")
    settings = PySettings(workspace=tmp_path, mcp_servers={n: McpServerConfig() for n in names})
    session = _extension(
        settings,
        slow=lambda: slow if not meter.closes else _directory(meter),
        ready=lambda: _directory(Meter()),
    )
    try:
        assert (await session.mcp_search(server="ready"))["errors"] == {}
        with monkeypatch.context() as mp:
            mp.setattr("py_agent.plugins.builtin.mcp_client.DISCOVERY_TIMEOUT", 0.5)
            result = await session.mcp_search(query="invoice")
        assert result["total"] == 1
        assert result["errors"] == {"slow": "discovery failed (timed out)"}
        assert meter.closes == 1
        recovered = await session.mcp_search(query="invoice")
        assert recovered["total"] == 2
        assert recovered["errors"] == {}
    finally:
        await session.close()


async def test_busy_server_does_not_block_search_or_lose_its_call(
    tmp_path: Path, monkeypatch
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    busy = FastMCP("Busy")

    @busy.tool
    async def work() -> str:
        started.set()
        await release.wait()
        return "finished"

    settings = PySettings(
        workspace=tmp_path, mcp_servers={"busy": McpServerConfig(), "ready": McpServerConfig()}
    )
    session = _extension(settings, busy=lambda: busy, ready=lambda: _directory(Meter()))
    try:
        assert (await session.mcp_search(server="ready"))["errors"] == {}
        async with asyncio.TaskGroup() as group:
            call = group.create_task(session.mcp_call("busy", "work"))
            await started.wait()
            with monkeypatch.context() as mp:
                mp.setattr("py_agent.plugins.builtin.mcp_client.DISCOVERY_TIMEOUT", 0.5)
                result = await session.mcp_search(query="invoice")
            release.set()
        assert call.result() == "finished"
        assert result["total"] == 1
        assert result["errors"] == {"busy": "busy (timed out)"}
    finally:
        await session.close()
