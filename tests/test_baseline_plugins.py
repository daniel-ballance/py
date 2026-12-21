"""Plugin boundaries across discovery, reload, model selection, HTTP and Textual."""

import json
import os
from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import pytest
from ag_ui.core import ActivitySnapshotEvent, EventType
from pydantic_ai import ModelMessage
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.native_tools import WebSearchTool

from py_agent.bootstrap import build_parser, build_settings_from_args
from py_agent.bootstrap.provider_commands import print_provider_statuses
from py_agent.config import PySettings
from py_agent.core.agent import supported_reasoning_levels
from py_agent.core.agent.providers import ProviderBindings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.chrome.panels import PluginPanels
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.modals.model_modal import cycle_scoped_model, resolve_model_query
from py_agent.interfaces.tui.session.commands import SlashCommandRouter
from py_agent.plugins import (
    PluginContext,
    PluginRegistry,
    ProviderExtension,
    PyPlugin,
    SlashCommand,
    TuiExtension,
)
from py_agent.protocol import ModelCatalogEntry, RunRequest
from py_agent.providers import match_scoped_models, resolve_model


@pytest.mark.parametrize("config", ["enabled_plugins = []", "no_plugins = true"])
def test_disabled_discovery_never_imports_plugins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: str
) -> None:
    def unexpected(**kwargs):
        pytest.fail("Entry points queried while plugins disabled")

    monkeypatch.setattr("py_agent.bootstrap.plugins.entry_points", unexpected)
    dropin = tmp_path / ".py" / "plugins" / "bad.py"
    dropin.parent.mkdir(parents=True)
    dropin.write_text("raise RuntimeError('imported')\n")
    (tmp_path / ".py" / "config.toml").write_text(config)
    registry = PluginRegistry()
    settings = build_settings_from_args(
        build_parser().parse_args(["--trust", "-w", str(tmp_path)]), plugins=registry
    )
    assert not registry.names
    assert not registry.reload(settings).names


def test_package_conventions_and_deleted_dropin(tmp_path: Path) -> None:
    package = tmp_path / ".py" / "plugins" / "sample"
    package.mkdir(parents=True)
    (package.parent / "disabled.py").write_text("raise AssertionError('disabled plugin ran')")
    (tmp_path / ".py" / "config.toml").write_text('disabled_plugins = ["disabled"]')
    (package / "defs.py").write_text("NAME = 'sample'")
    init = package / "__init__.py"
    init.write_text(
        "from .defs import NAME\nfrom py_agent.plugins import PyPlugin\n"
        "class Sample(PyPlugin):\n    name=NAME\n"
    )
    skill = package / "skills" / "sample"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: sample\ndescription: Example\n---\nExample")
    agents = package / "agents"
    agents.mkdir()
    (agents / "example.yaml").write_text(
        "name: example\ninstructions: Review carefully.\nmetadata:\n  read_only: true"
    )
    registry = PluginRegistry()
    args = build_parser().parse_args(["--trust", "-w", str(tmp_path), "--agent", "example"])
    settings = build_settings_from_args(args, plugins=registry)
    assert settings.active_agent == "example"
    assert not settings.shell_tools
    assert registry.skill_dirs == (package / "skills",)
    assert registry.agent_dirs == (agents,)
    init.unlink()
    rebuilt = registry.reload(settings)
    assert "sample" not in rebuilt.names
    assert not rebuilt.skill_dirs


async def _reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield "ok"


class _CustomPlugin(PyPlugin):
    name = "custom"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def provider(self, ctx: PluginContext) -> ProviderExtension:
        assert ctx.settings.model == "custom:a"

        def resolve(model_id: str, profile: str | None) -> FunctionModel:
            self.calls.append((model_id, profile))
            return FunctionModel(stream_function=_reply)

        async def models(refresh) -> list[ModelCatalogEntry]:
            return [ModelCatalogEntry(spec="custom:b", model_id="b", provider="custom")]

        return ProviderExtension(
            prefix=self.name, resolve=resolve, models=models, status=lambda: "available"
        )


async def test_custom_provider_initial_override_catalog_and_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plugin = _CustomPlugin()
    settings = PySettings(
        workspace=tmp_path,
        model="custom:a",
        model_overrides={
            "custom:b": {"context_window": 32000},
            "custom@work:b": {"context_window": 90000},
        },
    )
    plugins = PluginRegistry([plugin])
    async with LocalRuntime(settings, plugins=plugins) as runtime:
        catalog = await runtime.catalog.list_models()
        assert next(m.context_window for m in catalog if m.spec == "custom:b") == 32000
        request = RunRequest(thread_id="one", prompt="hi", model_override="custom@work:b")
        events = [ev async for ev in runtime.run_stream(request)]
        assert events[-1].type == EventType.RUN_FINISHED
        override = runtime._override_models.resolve("custom@work:b", fast_mode=None)
        assert isinstance(override, Model)
        assert override.context_window == 90000
    assert plugin.calls == [("a", None), ("b", "work")]
    print_provider_statuses(settings, plugins)
    assert "available" in capsys.readouterr().out
    plugin.name = "chatgpt"
    with pytest.raises(ValueError, match="reserved"):
        ProviderBindings(settings, plugins)


def test_subscription_label_and_model_identity() -> None:
    codex = ModelCatalogEntry(spec="openai-codex:gpt-5", model_id="gpt-5", provider="chatgpt")
    api = ModelCatalogEntry(spec="openai:gpt-5", model_id="gpt-5", provider="openai")
    alias = "chatgpt:gpt-5"
    assert resolve_model(alias) == codex.spec
    assert resolve_model("openai-chatgpt:gpt-5") == "openai-chatgpt:gpt-5"
    assert supported_reasoning_levels(alias) == supported_reasoning_levels(codex.spec)
    assert resolve_model_query(alias, [api, codex])[0] == codex
    assert match_scoped_models([api.spec, codex.spec], ["chatgpt:*"]) == [codex.spec]
    assert cycle_scoped_model(alias, [api, codex], ["chatgpt:*", "openai:*"]) == api


def test_command_collisions_are_rejected() -> None:
    def extension(command: str) -> TuiExtension:
        return TuiExtension(commands=[SlashCommand(command, "test", lambda _: None)])

    with pytest.raises(ValueError, match="reserved"):
        SlashCommandRouter([extension("help")])
    with pytest.raises(ValueError, match="Duplicate"):
        SlashCommandRouter([extension("hello"), extension("/HELLO")])


async def _plan(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls]:
    if len(messages) == 1:
        code = (
            "await write_plan(items=[{'id':'1','content':'Check tests',"
            "'active_form':'Checking tests','status':'in_progress'}])"
        )
        yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
    else:
        yield "done"


async def test_plan_view_over_http_is_thread_bound(tmp_path: Path) -> None:
    settings = PySettings(workspace=tmp_path, enabled_plugins=("plan",))
    local = LocalRuntime(settings, model=FunctionModel(stream_function=_plan))
    transport = httpx2.ASGITransport(app=create_http_app(local))
    async with local, RemoteHttpRuntime("http://test", transport=transport) as client:
        events = [ev async for ev in client.run_stream(RunRequest(thread_id="one", prompt="go"))]
        assert events[-1].type == EventType.RUN_FINISHED
        activity = [
            ev.content["kind"]
            for ev in events
            if isinstance(ev, ActivitySnapshotEvent) and ev.activity_type == "py.capability"
        ]
        assert any(kind.startswith("planning.") for kind in activity)
        assert "write_plan" in client.session_info("one").nested_tool_names
        assert "plan" in client.session_info("one").panels
        view = await client.catalog.session_panel("plan", "one")
        assert "Checking tests" in view.text
        assert view.badge == "plan:0/1"
        assert not (await client.catalog.session_panel("plan", "other")).text
        with pytest.raises(ValueError, match="Usage"):
            await client.catalog.session_panel("plan", "one", "bad")
        await client.catalog.session_panel("plan", "other", "clear")
        assert (await client.catalog.session_panel("plan", "one")).text == view.text
        await client.catalog.session_panel("plan", "one", "clear")
        assert not (await client.catalog.session_panel("plan", "one")).text


@pytest.mark.tui
async def test_live_plan_panel_tracks_active_thread(tmp_path: Path) -> None:
    settings = PySettings(workspace=tmp_path, enabled_plugins=("plan",))
    app = PyApp(LocalRuntime(settings, model=FunctionModel(stream_function=_plan)), settings)
    async with app.run_test(size=(100, 32)) as pilot:
        panel = app.query_one(PluginPanels)
        assert not panel.display
        composer = app.query_one(Composer)
        composer.load_text("make a plan")
        await pilot.press("enter")
        if app._active_task is not None:
            await app._active_task
        await pilot.pause()
        assert panel.display
        assert panel.badges() == "plan:0/1"
        composer.load_text("/new")
        await pilot.press("enter")
        await pilot.pause()
        assert not panel.display


async def test_web_only_offers_supported_native_tools(tmp_path: Path) -> None:
    class SearchOnly(FunctionModel):
        @classmethod
        def supported_native_tools(cls):
            return frozenset({WebSearchTool})

    settings = PySettings(workspace=tmp_path, enabled_plugins=("web",))
    async with LocalRuntime(settings, model=SearchOnly(stream_function=_reply)) as runtime:
        events = [ev async for ev in runtime.run_stream(RunRequest(thread_id="web", prompt="hi"))]
        assert events[-1].type == EventType.RUN_FINISHED, events[-1]
        info = runtime.session_info("web")
        assert info.native_tool_names == ["web_search"]
        assert info.tool_names == ["run_code"]


@pytest.mark.tui
async def test_reload_swaps_handlers_and_removes_deleted_dropins(tmp_path: Path) -> None:
    source = tmp_path / ".py" / "plugins" / "version.py"
    source.parent.mkdir(parents=True)
    source.write_text("""from py_agent.plugins import PyPlugin, TuiExtension, SlashCommand

class VersionPlugin(PyPlugin):
    name = "version"

    def tui_extension(self, ctx):
        command = SlashCommand("who", "Version", lambda arg: "first")
        return TuiExtension(commands=[command])
""")
    args = build_parser().parse_args(["--trust", "-w", str(tmp_path), "-m", "custom:test"])
    plugins = PluginRegistry()
    settings = build_settings_from_args(args, plugins=plugins)
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=_reply), plugins=plugins)
    app = PyApp(runtime, settings, plugins=plugins)

    async def who() -> str | None:
        act = await app._commands.dispatch("/who", runtime=runtime, current_model=settings.model)
        return act.notice

    async with app.run_test() as pilot:
        assert await who() == "first"
        start = source.stat().st_mtime_ns
        source.write_text(source.read_text().replace("first", "other"))
        os.utime(source, ns=(start, start))
        assert await app._modals.perform_reload() is not None
        assert await who() == "other"
        assert runtime.session_info("").model == "custom:test"
        source.write_text("def invalid:\n")
        assert await app._modals.perform_reload() is None
        assert await who() == "other"
        source.unlink()
        (tmp_path / ".py" / "config.toml").write_text("enabled_plugins = []")
        assert await app._modals.perform_reload() is not None
        await pilot.pause()
        assert "Unknown command" in (await who() or "")
        assert "/skill" not in app._commands.help_text()
        assert not runtime.list_skills()
        assert not plugins.names
