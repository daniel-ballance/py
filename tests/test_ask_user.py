"""Run Harness questions through real Py turns without a live provider."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from ag_ui.core import CustomEvent, EventType
from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.ask_user import DECLINED
from pydantic_ai_harness.sub_agents import DelegationTasks
from textual.widgets import Input, OptionList, Static

from py_agent.bootstrap.cli import build_parser, build_settings_from_args
from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.prompts.questions import QuestionDialog
from py_agent.plugins import PluginRegistry
from py_agent.protocol import EVENT_QUESTION, QuestionReply, RunRequest
from tests.pilot_helpers import (
    wait_for_screen,
    wait_for_screen_closed,
    wait_until,
    wait_until_idle,
)

_COLOR = {
    "header": "Color",
    "question": "Which [bold]color[/bold]?",
    "options": [{"label": "Red", "description": "Warm"}, {"label": "Blue"}],
}
_FEATURES = {
    "header": "Features",
    "question": "Which features?",
    "options": [{"label": "CLI"}, {"label": "TUI"}],
    "multi_select": True,
}


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PySettings:
    monkeypatch.setenv("PY_HOME", str(tmp_path / "global"))
    return PySettings(workspace=tmp_path, enabled_plugins=("ask_user",))


class _Script:
    def __init__(self, *, batch: bool = False, calls: int = 1) -> None:
        self.tools: list[set[str]] = []
        self.results: list[object] = []
        self.asked: list[str] = []
        questions = [_COLOR, _FEATURES, dict(_COLOR, header="Custom")] if batch else [_COLOR]
        self.calls = [
            json.dumps({"questions": questions if i == 0 else [dict(_COLOR, header=f"Color {i}")]})
            for i in range(calls)
        ]

    def runtime(self, settings: PySettings) -> LocalRuntime:
        return LocalRuntime(settings, model=FunctionModel(stream_function=self.respond))

    async def respond(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        tools = {t.name for t in info.function_tools}
        self.tools.append(tools)
        if "ask_user_question" in tools and len(messages) == 1:
            self.asked.append(str(messages))
            yield {
                i: DeltaToolCall(name="ask_user_question", json_args=args)
                for i, args in enumerate(self.calls)
            }
            return
        for part in messages[-1].parts:
            if isinstance(part, ToolReturnPart):
                self.results.append(part.content)
        yield "done"


def _request(thread: str = "main") -> RunRequest:
    return RunRequest(thread_id=thread, prompt="Test", interactive=True)


@pytest.mark.parametrize("extra", [[], ["--json"]])
def test_print_command_skips_builtin_discovery(settings: PySettings, extra: list[str]) -> None:
    directory = settings.resolved_workspace / ".py"
    directory.mkdir()
    (directory / "config.toml").write_text('enabled_plugins = ["ask_user", "plan"]\n')
    plugins = PluginRegistry()
    args = build_parser().parse_args(
        ["--trust", "-w", str(settings.workspace), "-p", "test", *extra]
    )
    build_settings_from_args(args, plugins=plugins)
    assert "ask_user" not in plugins.names
    assert "plan" in plugins.names


async def test_headless_and_disabled_turns_have_no_question_tool(settings: PySettings) -> None:
    for enabled, interactive in [(True, False), (False, True)]:
        script = _Script()
        cfg = settings if enabled else settings.model_copy(update={"no_plugins": True})
        async with script.runtime(cfg) as runtime:
            req = RunRequest(thread_id=str(enabled), prompt="test", interactive=interactive)
            events = [e async for e in runtime.run_stream(req)]
            assert events[-1].type == EventType.RUN_FINISHED
            assert script.tools == [{"run_code"}]
            assert "ask_user_question" not in str(runtime.session_info(req.thread_id))
            assert not any(isinstance(e, CustomEvent) and e.name == EVENT_QUESTION for e in events)


async def test_only_valid_live_replies_are_accepted(settings: PySettings) -> None:
    script = _Script()
    async with script.runtime(settings) as runtime:
        async for event in runtime.run_stream(_request()):
            if isinstance(event, CustomEvent) and event.name == EVENT_QUESTION:
                reply = QuestionReply(id=event.value["id"], answers={"Color": ["Blue"]})
                with pytest.raises(LookupError):
                    await runtime.catalog.answer_question("other", reply)
                for choices in (["Invalid"], ["Blue", "Red"], [], "   "):
                    bad = QuestionReply(id=reply.id, answers={"Color": choices})
                    with pytest.raises(ValueError, match="answer"):
                        await runtime.catalog.answer_question("main", bad)
                await runtime.catalog.answer_question("main", reply)
                with pytest.raises(LookupError):
                    await runtime.catalog.answer_question("main", reply)
        assert script.results == [{"Color": ["Blue"]}]
        assert "ask_user_question" in runtime.session_info("main").tool_names
        assert "ask_user_question" not in runtime.session_info("main").nested_tool_names
        assert "Blue" in str(await runtime.load_messages_snapshot("main"))


async def test_cancel_mid_question_leaves_no_waiter(settings: PySettings) -> None:
    script = _Script()
    async with script.runtime(settings) as runtime:
        async with asyncio.timeout(4):
            async for event in runtime.run_stream(_request()):
                if isinstance(event, CustomEvent) and event.name == EVENT_QUESTION:
                    assert runtime.cancel("main")
                    with pytest.raises(LookupError):
                        await runtime.catalog.answer_question(
                            "main", QuestionReply(id=event.value["id"], answers=None)
                        )
        assert script.asked
        assert script.results == []
        assert not runtime.cancel("main")


@pytest.mark.tui
async def test_choices_batch_and_custom_input(settings: PySettings) -> None:
    script = _Script(batch=True)
    app = PyApp(script.runtime(settings), settings, thread_id="main")
    async with app.run_test(size=(92, 30)) as pilot:
        app.query_one(Composer).load_text("test")
        await pilot.press("enter")
        dialog = await wait_for_screen(app, pilot, QuestionDialog)
        assert "[bold]" in str(dialog.query_one("#question-text", Static).render())
        await wait_until(
            pilot,
            lambda: dialog.query_one(OptionList).has_focus,
            description="QuestionDialog OptionList focus",
        )
        await pilot.press("down", "enter")
        await wait_until(
            pilot, lambda: dialog.question.multi_select, description="multi-select question"
        )
        await pilot.press("space", "down", "space", "enter", "tab")
        await wait_until(
            pilot, lambda: dialog.query_one(Input).has_focus, description="custom Input focus"
        )
        await pilot.press("a", "space", "b", "enter")
        await wait_until_idle(app, pilot)
        await wait_for_screen_closed(app, pilot, QuestionDialog)
        assert script.results == [
            {"Color": ["Blue"], "Features": ["CLI", "TUI"], "Custom": ["a b"]}
        ]


@pytest.mark.tui
async def test_escape_declines_and_the_next_call_still_works(settings: PySettings) -> None:
    script = _Script(calls=2)
    app = PyApp(script.runtime(settings), settings, thread_id="main")
    async with app.run_test(size=(60, 18)) as pilot:
        app.query_one(Composer).load_text("test")
        await pilot.press("enter")
        first_dialog = await wait_for_screen(app, pilot, QuestionDialog)
        first = first_dialog.question.header
        await wait_until(
            pilot,
            lambda: (
                first_dialog.query_one(OptionList).size.height > 0
                and first_dialog.query_one(OptionList).has_focus
            ),
            description="QuestionDialog OptionList layout and focus",
        )
        await pilot.press("escape")
        await wait_until(
            pilot,
            lambda: (
                isinstance(app.screen, QuestionDialog)
                and app.screen.is_mounted
                and app.screen.question.header != first
                and app.screen.query_one(OptionList).has_focus
            ),
            description="second QuestionDialog OptionList focus",
        )
        assert isinstance(app.screen, QuestionDialog)
        second = app.screen.question.header
        assert second != first
        await pilot.press("enter")
        await wait_until_idle(app, pilot)
        assert len(script.results) == 2
        assert DECLINED in script.results
        assert {second: ["Red"]} in script.results


async def test_questions_stay_with_the_parent(settings: PySettings) -> None:
    children: list[str] = []
    steps = [
        {0: DeltaToolCall(name="load_capability", json_args='{"id":"sub_agents"}')},
        {
            i: DeltaToolCall(
                name="delegate_task", json_args=json.dumps({"agent_name": name, "task": "inspect"})
            )
            for i, name in enumerate(("self", "critic"))
        },
    ]

    async def respond(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        tools = {t.name for t in info.function_tools}
        if DelegationTasks.child_id() is not None:
            assert "ask_user_question" not in tools
            children.append(str(messages))
            yield "child"
        elif steps:
            assert "ask_user_question" in tools
            yield steps.pop(0)
        else:
            yield "done"

    settings.project_trusted = True
    settings.enabled_plugins = ("subagents", "ask_user")
    folder = settings.resolved_workspace / ".py" / "agents"
    folder.mkdir(parents=True)
    (folder / "critic.yaml").write_text("name: critic\nmetadata:\n  read_only: true\n")
    async with LocalRuntime(settings, model=FunctionModel(stream_function=respond)) as runtime:
        events = [e async for e in runtime.run_stream(_request())]
        assert events[-1].type == EventType.RUN_FINISHED
    assert len(children) == 2
    assert all("ask_user_question" not in msg for msg in children)
    assert any("ask_parent" in msg for msg in children)


@pytest.mark.tui
async def test_turn_cancellation_closes_unanswered_dialog(settings: PySettings) -> None:
    script = _Script()
    runtime = script.runtime(settings)
    app = PyApp(runtime, settings, thread_id="main")
    async with app.run_test(size=(80, 25)) as pilot:
        app.query_one(Composer).load_text("test")
        await pilot.press("enter")
        await wait_for_screen(app, pilot, QuestionDialog)
        assert runtime.cancel("main")
        await wait_until_idle(app, pilot)
        await wait_for_screen_closed(app, pilot, QuestionDialog)
        assert script.results == []
