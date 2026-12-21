"""Tests for Track 1: model-aware reasoning efforts, ! vs !! shell, prompt history, and /theme."""

import asyncio
import os
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Self

import pytest
from ag_ui.core import BaseEvent, MessagesSnapshotEvent, RunFinishedEvent, RunStartedEvent

from py_agent.config import PySettings
from py_agent.core.agent import clamp_reasoning_for_model, supported_reasoning_levels
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.tools import shell_exec
from py_agent.interfaces.tui.transcript.widgets import (
    Composer,
    StatusBar,
    SystemNoticeCard,
    ToolCallCard,
)
from py_agent.protocol import (
    CompactionSummary,
    ForkResult,
    ModelCatalogEntry,
    ReloadSummary,
    RunRequest,
    SessionInfo,
    SessionSummary,
    SkillSummary,
)


def test_supported_reasoning_levels_match_pydantic_ai_provider_profiles() -> None:
    top_tier = ("low", "medium", "high", "xhigh", "max")
    assert supported_reasoning_levels("openai-codex:gpt-6.3-astra") == top_tier
    assert supported_reasoning_levels("openai:gpt-6.3-astra") == top_tier
    assert "max" not in supported_reasoning_levels("openai-chat:gpt-6.3-astra")
    assert supported_reasoning_levels("openai:gpt-5.2-pro") == ("medium", "high", "xhigh")
    assert supported_reasoning_levels("openai:o3") == ("low", "medium", "high")
    assert supported_reasoning_levels("openai:gpt-4o") == ()
    assert "off" in supported_reasoning_levels("openai:gpt-5.4")
    assert "minimal" not in supported_reasoning_levels("openai:gpt-5.4")
    assert "minimal" in supported_reasoning_levels("openai:gpt-5")

    assert supported_reasoning_levels("anthropic:claude-opus-4-7") == (
        "off",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    )
    assert supported_reasoning_levels("anthropic:claude-opus-4-6") == (
        "off",
        "low",
        "medium",
        "high",
        "max",
    )
    assert supported_reasoning_levels("google:gemini-2.5-pro") == (
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
    )
    assert supported_reasoning_levels("google:gemini-3-pro-preview") == ("low", "high")
    for neon in ("google:gemini-4-neon", "google-ai:gemini-4-neon"):
        assert supported_reasoning_levels(neon) == ("off", "low", "medium", "high", "xhigh")
    assert supported_reasoning_levels("google:gemini-4-carbon") == ("off", "low", "medium", "high")
    assert supported_reasoning_levels("google:gemini-2.0-flash") == ()

    assert clamp_reasoning_for_model("openai-codex:gpt-6.3-astra", "off") == "low"
    assert clamp_reasoning_for_model("openai-codex:gpt-6.3-astra", "max") == "max"
    assert clamp_reasoning_for_model("google:gemini-4-carbon", "max") == "high"
    assert clamp_reasoning_for_model("openai:gpt-4o", "high") == "off"


class _RecordingRuntime:
    """Stub runtime recording RunRequest prompts and reasoning effort overrides."""

    def __init__(self, *, model: str, levels: list[str], default_effort: str) -> None:
        self._model = model
        self._levels = levels
        self._default_effort = default_effort
        self.requests: list[RunRequest] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, _exc_type, _exc_val, _exc_tb, /) -> None:
        return None

    def session_info(self, thread_id: str) -> SessionInfo:
        return SessionInfo(
            thread_id=thread_id,
            model=self._model,
            workspace="/workspace/demo",
            skills_count=0,
            tool_names=["run_code", "shell"],
            reasoning_effort=self._default_effort,
            reasoning_levels=list(self._levels),
        )

    async def run_stream(self, request: RunRequest, /) -> AsyncIterator[BaseEvent]:
        self.requests.append(request)
        yield RunStartedEvent(thread_id=request.thread_id, run_id="r1")
        yield RunFinishedEvent(thread_id=request.thread_id, run_id="r1")

    async def steer(self, thread_id: str, request: object) -> bool:
        _ = thread_id, request
        return False

    def cancel(self, thread_id: str) -> bool:
        _ = thread_id
        return False

    async def list_sessions(self) -> list[SessionSummary]:
        return []

    async def new_session(self) -> str:
        return "s-track1"

    async def load_messages_snapshot(self, thread_id: str) -> MessagesSnapshotEvent:
        _ = thread_id
        return MessagesSnapshotEvent(messages=[])

    async def compact_session(
        self,
        thread_id: str,
        *,
        keep_recent_messages: int | None = None,
        focus: str | None = None,
        model_override: str | None = None,
        fast_mode: bool | None = None,
    ) -> CompactionSummary:
        _ = keep_recent_messages, focus, model_override, fast_mode
        return CompactionSummary(
            thread_id=thread_id,
            messages_before=0,
            messages_after=0,
            cleared_tool_returns=0,
            compacted=False,
        )

    async def fork_session(
        self,
        thread_id: str,
        *,
        run_id: str | None = None,
        label: str | None = None,
    ) -> ForkResult:
        _ = (run_id, label)
        msg = f"No checkpoint for {thread_id}"
        raise LookupError(msg)

    def list_skills(self) -> list[str]:
        return []

    async def list_skill_summaries(self) -> list[SkillSummary]:
        return []

    async def render_skill_prompt(self, skill_name: str, arguments: str = "") -> str:
        _ = arguments
        msg = f"Unknown skill: {skill_name}"
        raise LookupError(msg)

    @property
    def catalog(self) -> Self:
        return self

    async def list_models(self) -> list[ModelCatalogEntry]:
        return []

    async def rename_session(self, thread_id: str, label: str) -> SessionSummary:
        return SessionSummary(thread_id=thread_id, run_count=0, label=label)

    async def delete_session(self, thread_id: str) -> bool:
        _ = thread_id
        return True

    async def reload(self) -> ReloadSummary:
        return ReloadSummary(skills_count=0, agents_count=0, models_count=0, model=self._model)


@pytest.mark.tui
async def test_bang_vs_double_bang_context_history_shift_tab_and_theme(tmp_path: Path) -> None:
    runtime = _RecordingRuntime(
        model="openai-codex:gpt-6.3-astra",
        levels=["low", "medium", "high", "xhigh"],
        default_effort="low",
    )
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "t1.db")
    app = PyApp(runtime, settings)

    async with app.run_test(size=(110, 32)) as pilot:
        composer = app.query_one("#composer", Composer)
        status_bar = app.query_one("#status-bar", StatusBar)

        composer.load_text("!! echo secret-no-context")
        await pilot.press("enter")
        await pilot.pause()
        await app._bang.wait_all()
        await pilot.pause()

        composer.load_text("! echo visible-in-context")
        await pilot.press("enter")
        await pilot.pause()
        await app._bang.wait_all()
        await pilot.pause()

        cards = list(app.query(ToolCallCard))
        assert len(cards) == 2
        assert "excluded from context" in str(cards[0]._footer_view.render())
        assert "excluded from context" not in str(cards[1]._footer_view.render())

        await pilot.press("shift+tab")
        await pilot.pause()
        assert "• medium" in str(status_bar.render())

        composer.load_text("/reasoning off")
        await pilot.press("enter")
        await pilot.pause()
        assert any(
            "Unsupported reasoning effort" in str(n.render()) for n in app.query(SystemNoticeCard)
        )

        composer.load_text("/theme nord")
        await pilot.press("enter")
        await pilot.pause()
        assert app.theme == "nord"

        composer.load_text("What did I just run?")
        await pilot.press("enter")
        await pilot.pause()
        if app._active_task is not None:
            await app._active_task
        await pilot.pause()

        assert len(runtime.requests) == 1
        sent = runtime.requests[0]
        assert "visible-in-context" in sent.prompt
        assert "secret-no-context" not in sent.prompt
        assert sent.reasoning_effort == "medium"

        composer.load_text("unsent draft")
        composer.move_cursor((0, 4))
        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "What did I just run?"

        await pilot.press("down")
        await pilot.pause()
        assert composer.text == "unsent draft"


@pytest.mark.tui
async def test_late_bang_output_stays_with_originating_session(tmp_path: Path, monkeypatch) -> None:
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def delayed(command: str, cwd: Path) -> tuple[str, int]:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
        return "old output", 0

    monkeypatch.setattr(shell_exec, "execute_direct_shell", delayed)
    runtime = _RecordingRuntime(model="test", levels=["low"], default_effort="low")
    app = PyApp(runtime, PySettings(workspace=tmp_path), thread_id="original")
    async with app.run_test() as pilot:
        composer = app.query_one(Composer)
        composer.load_text("!echo old")
        await pilot.press("enter")
        await asyncio.wait_for(started.wait(), 3)
        await app._handle_slash_command("/new")
        await asyncio.wait_for(app._bang.wait_all(), 3)
        assert cancelled.is_set()
        composer.load_text("fresh prompt")
        await pilot.press("enter")
        await pilot.pause()
        assert runtime.requests[0].thread_id != "original"
        assert runtime.requests[0].prompt == "fresh prompt"


@pytest.mark.tui
@pytest.mark.parametrize("action", ["escape", "exit"])
async def test_client_shell_cancel_reaps_the_process(tmp_path: Path, action: str) -> None:
    runtime = _RecordingRuntime(model="test", levels=["low"], default_effort="low")
    app = PyApp(runtime, PySettings(workspace=tmp_path))
    async with app.run_test() as pilot:
        app.query_one(Composer).load_text("!!echo $$ > owner; exec sleep 60")
        await pilot.press("enter")
        async with asyncio.timeout(4):
            while not (tmp_path / "owner").exists():
                await pilot.pause(0.01)
        pid = int((tmp_path / "owner").read_text())
        if action == "escape":
            await pilot.press("escape")
            await asyncio.wait_for(app._bang.wait_all(), 3)
            assert "cancelled" in str(app.query_one(ToolCallCard)._result_view.render())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


async def test_client_shell_timeout_and_output_limit(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(shell_exec, "DIRECT_SHELL_TIMEOUT_SECONDS", 0.25)
    result, status = await shell_exec.execute_direct_shell(
        "echo $$ > pid; sleep 60; wait", tmp_path
    )
    assert status == 124
    assert "timed out" in result
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)
    monkeypatch.setattr(shell_exec, "MAX_SHELL_BYTES", 8)
    result, status = await shell_exec.execute_direct_shell("printf abcdefghijkl", tmp_path)
    assert status == 0
    assert result == "abcdefgh\n… (truncated)"


@pytest.mark.tui
async def test_blank_shell_command_shows_usage(tmp_path: Path) -> None:
    runtime = _RecordingRuntime(model="test", levels=["low"], default_effort="low")
    app = PyApp(runtime, PySettings(workspace=tmp_path))
    async with app.run_test() as pilot:
        app.query_one(Composer).load_text("!!")
        await pilot.press("enter")
        assert "Usage: !<cmd>" in str(app.query(SystemNoticeCard).last().render())
        assert not runtime.requests


async def test_shell_without_capture_pipe_fails_explicitly() -> None:
    proc = await asyncio.create_subprocess_exec("/bin/sh", "-c", "exit 0")
    await proc.wait()
    with pytest.raises(RuntimeError, match="Missing shell output stream"):
        await shell_exec._collect(proc)


async def test_shell_cancel_without_process_groups(monkeypatch) -> None:

    proc = await asyncio.create_subprocess_exec(
        "/bin/sh", "-c", "exec sleep 60", stdout=asyncio.subprocess.PIPE
    )
    monkeypatch.setattr(shell_exec, "os", SimpleNamespace(name="nt"))
    task = asyncio.create_task(shell_exec._collect(proc))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=3)
    assert proc.returncode is not None
