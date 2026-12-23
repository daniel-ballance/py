"""Exercise real Harness task control with scripted models and no network."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import pytest
from ag_ui.core import ActivitySnapshotEvent, BaseEvent, EventType
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai_harness.sub_agents import DelegationTasks
from textual.widgets import Static

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.chrome.panels import PanelDetail, PluginPanels
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.tools.card import ToolCallCard
from py_agent.plugins import PluginContext, ProviderExtension, PyPlugin
from py_agent.plugins.builtin import builtin_registry
from py_agent.plugins.builtin.delegation import DelegationSession
from py_agent.protocol import RunRequest
from tests.pilot_helpers import (
    wait_for_screen,
    wait_for_screen_closed,
    wait_until,
    wait_until_idle,
)


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PySettings:
    monkeypatch.setenv("PY_HOME", str(tmp_path / "global"))
    return PySettings(workspace=tmp_path, enabled_plugins=("subagents", "plan"))


def _call(name: str, **args: object) -> DeltaToolCall:
    return DeltaToolCall(name=name, json_args=json.dumps(args))


class _Scripts(PyPlugin):
    name = "sample"

    def __init__(self) -> None:
        self.actions: list[DeltaToolCalls] = []
        self.parent: list[list[ModelMessage]] = []
        self.children: list[tuple[str, str, object, list[ModelMessage]]] = []
        self.parameters: list[AgentInfo] = []
        self.ask = False
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()

    def provider(self, ctx: PluginContext) -> ProviderExtension:
        _ = ctx
        return ProviderExtension(prefix="sample", resolve=lambda name, _profile: self.model(name))

    def model(self, name: str) -> FunctionModel:
        async def respond(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | DeltaToolCalls]:
            child = DelegationTasks.child_id()
            if child is not None:
                self.children.append(
                    (child, name, info.model_request_parameters.thinking, list(messages))
                )
                self.started.set()
                await self.release.wait()
                if len(messages) == 1 and name != "review":
                    code = (
                        "print(await ask_parent(question='Which color?'))"
                        if self.ask
                        else f"print('private-{child}')"
                    )
                    yield {0: _call("run_code", code=code)}
                    return
                yield f"verdict from {name}"
                return
            self.parent.append(list(messages))
            self.parameters.append(info)
            if self.actions:
                if "delegate_task" not in {t.name for t in info.function_tools}:
                    yield {0: _call("load_capability", id="sub_agents")}
                    return
                yield self.actions.pop(0)
                return
            yield "done"

        return FunctionModel(
            stream_function=respond, model_name=name, profile=ModelProfile(supports_thinking=True)
        )

    def runtime(self, settings: PySettings) -> LocalRuntime:
        registry = builtin_registry(settings)
        registry.register(self)
        return LocalRuntime(settings, plugins=registry, model=self.model("default"))

    def delegate(self, agent: str = "self", **args: object) -> None:
        self.actions.append({0: _call("delegate_task", agent_name=agent, task="inspect", **args)})


async def _turn(runtime: LocalRuntime, thread: str = "main") -> list[BaseEvent]:
    req = RunRequest(
        thread_id=thread,
        prompt="parent only",
        model_override="sample:active",
        reasoning_effort="high",
    )
    events = [e async for e in runtime.run_stream(req)]
    assert events[-1].type == EventType.RUN_FINISHED, events[-1]
    return events


async def _owner(runtime: LocalRuntime) -> DelegationTasks:
    extension = runtime._bindings.extensions["subagents"]
    assert isinstance(extension, DelegationSession)
    return await extension.tasks()


def _menu(settings: PySettings) -> None:
    settings.plugins["subagents"] = {
        "models": {
            "big brain": {
                "model": "sample:alternate",
                "reasoning_effort": "low",
                "description": "tricky work",
            }
        }
    }


async def test_concurrent_pairs_get_independent_histories_and_resume(settings: PySettings) -> None:
    _menu(settings)
    scripts = _Scripts()
    scripts.actions.append(
        {
            0: _call("delegate_task", agent_name="self", task="one"),
            1: _call("delegate_task", agent_name="self", task="two", model="big brain"),
        }
    )
    async with scripts.runtime(settings) as runtime:
        events = await _turn(runtime)
        assert any(
            isinstance(e, ActivitySnapshotEvent)
            and e.content.get("kind") == "sub_agents.task_started"
            for e in events
        )
        info = scripts.parameters[1]
        tools = {t.name: t for t in info.function_tools}
        assert {
            "delegate_task",
            "list_tasks",
            "message_task",
            "answer_task",
            "check_task",
            "cancel_task",
        } <= tools.keys()
        schema = tools["delegate_task"].parameters_json_schema["properties"]
        assert schema["model"]["enum"] == ["big brain"]
        assert {"background", "resume"} <= schema.keys()
        assert "reasoning_effort" not in schema
        assert all(
            s in str(scripts.parent[1]) for s in ("low reasoning", "big brain", "tricky work")
        )
        assert {(name, effort) for _, name, effort, _ in scripts.children} == {
            ("active", "high"),
            ("alternate", "low"),
        }
        owner = await _owner(runtime)
        assert len(owner.records) == 2
        for record in owner.records.values():
            history = str(owner.history(record.id))
            assert f"private-{record.id}" in history
            assert "parent only" not in history
            assert all(
                f"private-{other}" not in history for other in owner.records if other != record.id
            )
        assert "private-" not in str(await runtime.load_messages_snapshot("main"))
        assert [item.thread_id for item in await runtime.list_sessions()] == ["main"]
        selected = next(t.id for t in owner.records.values() if t.model == "big brain")
    async with scripts.runtime(settings) as runtime:
        scripts.children.clear()
        scripts.delegate(resume=selected)
        await _turn(runtime)
        assert len(scripts.children) == 1
        child, name, effort, messages = scripts.children[0]
        assert (child, name, effort) == (selected, "alternate", "low")
        assert f"private-{selected}" in str(messages)
        assert "private-" not in str(scripts.parent)
        assert len((await _owner(runtime)).records) == 2
        assert await runtime.catalog.delete_session("main")
        assert not (await _owner(runtime)).records


async def test_yaml_model_wins_and_child_history_is_independent(settings: PySettings) -> None:
    settings.project_trusted = True
    directory = settings.resolved_workspace / ".py" / "agents"
    directory.mkdir(parents=True)
    (directory / "critic.yaml").write_text(
        "name: critic\nmodel: sample:review\n"
        "metadata:\n  read_only: true\n  reasoning_effort: medium\n"
    )
    scripts = _Scripts()
    scripts.delegate("critic")
    async with scripts.runtime(settings) as runtime:
        await _turn(runtime)
        child, name, effort, messages = scripts.children[0]
        assert (name, effort) == ("review", "medium")
        assert "parent only" not in str(messages)
        assert "verdict from review" in str((await _owner(runtime)).history(child))
        tool = next(t for t in scripts.parameters[1].function_tools if t.name == "delegate_task")
        assert "model" not in tool.parameters_json_schema["properties"]


async def test_background_task_http_progress_report_and_thread_isolation(
    settings: PySettings,
) -> None:
    scripts = _Scripts()
    scripts.release.clear()
    scripts.delegate(background=True)
    async with scripts.runtime(settings) as runtime:
        await _turn(runtime)
        await asyncio.wait_for(scripts.started.wait(), timeout=3)
        child = scripts.children[0][0]
        owner = await _owner(runtime)
        transport = httpx2.ASGITransport(app=create_http_app(runtime))
        async with RemoteHttpRuntime("http://test", transport=transport) as remote:
            live = await remote.catalog.session_panel("subagents", "main")
            assert live.refresh
            assert "1 running" in live.text
            assert child[:8] in live.text
            assert live.badge == ""
            assert live.footer == "subagents ▸ 1 · $0.000"
            assert not (await remote.catalog.session_panel("subagents", "elsewhere")).text
            with pytest.raises(ValueError, match="unique task"):
                await remote.catalog.session_panel("subagents", "elsewhere", f"cancel {child}")
            scripts.release.set()
            await asyncio.wait_for(owner.wait_children(None), timeout=3)
            view = await remote.catalog.session_panel("subagents", "main", child[:8])
            assert not view.refresh
            assert view.footer == "subagents ✓ 1 · $0.000"
            assert "verdict from active" in view.notice
            assert f"private-{child}" in view.detail
        assert not owner.records[child].delivered
        await _turn(runtime)
        assert "verdict from active" in str(scripts.parent[-1])
        assert owner.records[child].delivered
        assert "private-" not in str(scripts.parent)


@pytest.mark.parametrize(
    "options",
    [
        {"models": {"bad": {"model": "sample:other"}}},
        {"models": {"bad": {"model": "sample:other", "reasoning_effort": "xhigh"}}},
        {"models": {"bad": {"model": "bogus", "reasoning_effort": "high"}}},
        {"models": {"bad": {"model": "sample:other", "reasoning_effort": True}}},
        {"max_running_tasks": 0},
        {"max_typo": 2},
    ],
)
def test_invalid_settings_rejected(settings: PySettings, options: dict[str, object]) -> None:
    settings.plugins["subagents"] = options
    with pytest.raises(ValueError, match=r"validation error|does not support"):
        _Scripts().runtime(settings)


@pytest.mark.tui
async def test_live_background_panel_and_expandable_card(settings: PySettings) -> None:
    scripts = _Scripts()
    scripts.release.clear()
    scripts.delegate(background=True)
    runtime = scripts.runtime(settings)
    app = PyApp(runtime, settings, thread_id="main")
    async with app.run_test(size=(96, 32)) as pilot:
        app.query_one(Composer).load_text("test")
        await pilot.press("enter")
        await wait_until_idle(app, pilot)
        panel = app.query_one(PluginPanels)
        await wait_until(
            pilot,
            lambda: "1 running" in str(panel.render()),
            description="running subagent in panel",
        )
        card = next(c for c in app.query(ToolCallCard) if c.tool_name == "delegate_task")
        assert card.size.height == 1
        await pilot.press("ctrl+o")
        await wait_until(
            pilot,
            lambda: "acceptance receipt" in str(card._result_view.render()),
            description="expanded delegate_task receipt",
        )
        view = await runtime.catalog.session_panel(
            "subagents", "main", "cancel " + scripts.children[0][0]
        )
        assert "cancelled" in view.notice
        await wait_until(
            pilot,
            lambda: not panel.display,
            max_wait=5.0,
            description="subagents panel to hide after cancel",
        )


@pytest.mark.tui
async def test_child_inspection_opens_separately_after_restarting(settings: PySettings) -> None:
    scripts = _Scripts()
    scripts.delegate()
    async with scripts.runtime(settings) as runtime:
        await _turn(runtime)
        child = scripts.children[0][0]
    app = PyApp(scripts.runtime(settings), settings, thread_id="main")
    async with app.run_test(size=(96, 32)) as pilot:
        app.query_one(Composer).load_text(f"/subagents {child[:8]}")
        await pilot.press("enter")
        panel = await wait_for_screen(app, pilot, PanelDetail)
        detail = str(panel.query_one("#panel-content", Static).render())
        assert f"private-{child}" in detail
        assert "parent only" not in detail
        await pilot.press("escape")
        await wait_for_screen_closed(app, pilot, PanelDetail)


async def test_ask_parent_and_answer_from_following_turn(settings: PySettings) -> None:
    scripts = _Scripts()
    scripts.ask = True
    scripts.delegate()
    async with scripts.runtime(settings) as runtime:
        await _turn(runtime)
        owner = await _owner(runtime)
        task = next(iter(owner.records.values()))
        assert task.pending_question == "Which color?"
        view = await runtime.catalog.session_panel("subagents", "main")
        assert "Which color?" in view.text
        scripts.actions.append({0: _call("answer_task", task_id=task.id, answer="violet")})
        await _turn(runtime)
        await asyncio.wait_for(owner.wait_children(None), timeout=3)
        assert task.outcome == "ok"
        assert "violet" in str(owner.history(task.id))


async def test_inspect_and_stop_foreground_child_during_parent_turn(settings: PySettings) -> None:
    scripts = _Scripts()
    scripts.release.clear()
    scripts.delegate()
    async with scripts.runtime(settings) as runtime:
        running = asyncio.create_task(_turn(runtime))
        await asyncio.wait_for(scripts.started.wait(), timeout=3)
        task = scripts.children[0][0]
        status = await runtime.catalog.session_panel("subagents", "main", task)
        assert task in status.detail
        await runtime.catalog.session_panel("subagents", "main", f"cancel {task}")
        await asyncio.wait_for(running, timeout=3)
        assert (await _owner(runtime)).records[task].user_stopped
