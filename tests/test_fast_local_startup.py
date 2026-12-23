"""Regression tests for fast local TUI startup with deferred core imports and runtime boot."""

import asyncio
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from ag_ui.core import BaseEvent, RunStartedEvent
from pydantic_ai import ModelMessage
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.function import AgentInfo, FunctionModel
from textual.events import DescendantFocus
from textual.message import Message

from py_agent.bootstrap.cli import build_parser, main
from py_agent.bootstrap.local_startup import _preload_local_runtime_modules, can_defer_local_tui
from py_agent.config import PySettings, load_settings
from py_agent.config.trust import TrustChoice
from py_agent.core.session import LocalRuntime, list_persisted_sessions_readonly
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.boot.runtime import DeferredRuntime
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.transcript.widgets import UserMessageCard
from py_agent.plugins import PluginRegistry
from py_agent.protocol import AgentRuntime, RunRequest


def _make_local_runtime(
    tmp_path: Path,
    seen_prompts: list[str],
    *,
    reply: str = "EARLY_OK",
) -> tuple[LocalRuntime, PySettings, PluginRegistry]:
    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        _ = info
        user_parts = [
            getattr(part, "content", "")
            for part in messages[-1].parts
            if getattr(part, "part_kind", "") == "user-prompt"
        ]
        seen_prompts.append("".join(str(p) for p in user_parts))
        yield reply

    settings = PySettings(
        workspace=tmp_path,
        model="test",
        enabled_plugins=(),
        session_db=tmp_path / ".py" / "sessions.db",
        project_trusted=True,
    )
    plugins = PluginRegistry()
    runtime = LocalRuntime(
        settings,
        plugins=plugins,
        model=FunctionModel(stream_function=respond),
    )
    return runtime, settings, plugins


def test_cli_reasoning_and_builtin_plugins_avoid_pydantic_ai_imports(tmp_path: Path) -> None:
    code = f"""
import sys
from py_agent.bootstrap.cli import build_parser, build_settings_from_args
from py_agent.plugins import PluginRegistry
from py_agent.plugins.builtin import BUILTIN_PLUGIN_FACTORIES, register_builtin_plugins

args = build_parser().parse_args(["-w", {str(tmp_path)!r}, "--reasoning", "high", "--no-trust"])
settings = build_settings_from_args(args)
assert settings.reasoning_effort == "high"
registry = PluginRegistry()
register_builtin_plugins(registry, tuple(BUILTIN_PLUGIN_FACTORIES))
forbidden = (
    "py_agent.core.agent",
    "py_agent.core.session",
    "pydantic_ai",
    "pydantic_ai_harness",
)
for mod in forbidden:
    assert mod not in sys.modules, f"Unexpected eager import: {{mod}}"
"""
    env = dict(os.environ, PY_HOME=str(tmp_path / "py_home"))
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], True),
        (["-w", "."], True),
        (["-m", "test", "--reasoning", "high", "--no-trust"], True),
        (["--trust", "--no-plugins"], True),
        (["--acp"], False),
        (["--serve"], False),
        (["--connect", "http://127.0.0.1:8765"], False),
        (["-p", "hello"], False),
        (["--sessions"], False),
        (["--skills"], False),
        (["--plugins"], False),
        (["--providers"], False),
        (["--agents"], False),
        (["-s", "thread-1"], False),
        (["-r"], False),
        (["-r", "thread-1"], False),
        (["-c"], False),
        (["--startup-prompt", "continue"], False),
        (["--agent", "critic"], False),
    ],
)
def test_can_defer_local_tui_scopes_to_fresh_local_launches(
    argv: list[str], *, expected: bool
) -> None:
    args = build_parser().parse_args(argv)
    assert can_defer_local_tui(args) is expected


@pytest.mark.tui
async def test_deferred_boot_accepts_typing_immediately_and_preserves_input_and_focus(
    tmp_path: Path,
) -> None:
    seen: list[str] = []
    release = asyncio.Event()
    loader_loops: list[asyncio.AbstractEventLoop] = []
    settings = PySettings(
        workspace=tmp_path,
        model="test",
        enabled_plugins=(),
        session_db=tmp_path / ".py" / "sessions.db",
    )

    async def loader() -> tuple[AgentRuntime, PySettings, PluginRegistry]:
        loader_loops.append(asyncio.get_running_loop())
        await release.wait()
        return _make_local_runtime(tmp_path, seen)

    app = PyApp(DeferredRuntime(loader), settings)
    messages: list[Message] = []
    async with app.run_test(size=(100, 32), message_hook=messages.append) as pilot:
        composer = app.query_one("#composer", Composer)
        first_focus = next(msg.widget for msg in messages if isinstance(msg, DescendantFocus))
        assert first_focus is composer
        assert not app._startup.is_ready
        assert app.focused is composer
        for ch in "hello draft":
            await pilot.press(ch)
        assert composer.text == "hello draft"
        assert not app._startup.is_ready

        release.set()
        assert await app._startup.wait()
        await pilot.pause()

        assert app.startup_error is None
        assert composer.text == "hello draft"
        assert app.focused is composer
        assert len(app._state.turn_state.session_id) > 0
        assert loader_loops == [asyncio.get_running_loop()]


@pytest.mark.tui
async def test_early_prompt_submission_runs_once_and_persists_session(tmp_path: Path) -> None:
    seen: list[str] = []
    release = asyncio.Event()
    settings = PySettings(
        workspace=tmp_path,
        model="test",
        enabled_plugins=(),
        session_db=tmp_path / ".py" / "sessions.db",
    )

    async def loader() -> tuple[AgentRuntime, PySettings, PluginRegistry]:
        await release.wait()
        return _make_local_runtime(tmp_path, seen, reply="ONCE_REPLY")

    app = PyApp(DeferredRuntime(loader), settings)
    async with app.run_test(size=(100, 32)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("ship it")
        await pilot.press("enter")
        await pilot.pause()

        assert composer.text == ""
        assert len(seen) == 0
        assert len(app._startup.pending) == 1

        # Continue drafting a follow-up while boot is still pending.
        composer.load_text("next draft")
        release.set()
        assert await app._startup.wait()
        await pilot.pause()
        assert app._active_task is not None
        await asyncio.wait_for(app._active_task, timeout=5.0)
        await pilot.pause()

        assert seen == ["ship it"]
        cards = list(app.query(UserMessageCard))
        assert len(cards) == 1
        assert composer.text == "next draft"

    sessions = await list_persisted_sessions_readonly(settings)
    assert len(sessions) == 1
    assert sessions[0].run_count == 1


@pytest.mark.tui
async def test_escape_restores_early_submitted_prompt_without_running(tmp_path: Path) -> None:
    seen: list[str] = []
    release = asyncio.Event()
    settings = PySettings(
        workspace=tmp_path,
        model="test",
        enabled_plugins=(),
        session_db=tmp_path / ".py" / "sessions.db",
    )

    async def loader() -> tuple[AgentRuntime, PySettings, PluginRegistry]:
        await release.wait()
        return _make_local_runtime(tmp_path, seen)

    app = PyApp(DeferredRuntime(loader), settings)
    async with app.run_test(size=(100, 32)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("cancelled early")
        await pilot.press("enter")
        await pilot.pause()
        assert len(app._startup.pending) == 1

        await pilot.press("escape")
        await pilot.pause()
        assert composer.text == "cancelled early"
        assert len(app._startup.pending) == 0

        release.set()
        assert await app._startup.wait()
        await pilot.pause()
        assert seen == []


@pytest.mark.tui
async def test_quit_during_deferred_boot_cancels_loader_cleanly(tmp_path: Path) -> None:
    cancelled = False
    entered = False
    settings = PySettings(workspace=tmp_path, model="test", enabled_plugins=())

    async def blocked_loader() -> tuple[AgentRuntime, PySettings, PluginRegistry]:
        nonlocal cancelled, entered
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled = True
            raise
        entered = True
        return _make_local_runtime(tmp_path, [])

    app = PyApp(DeferredRuntime(blocked_loader), settings)
    async with app.run_test(size=(100, 32)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("/quit")
        await pilot.press("enter")
        await pilot.pause()

    assert cancelled is True
    assert entered is False
    assert app.startup_error is None


@pytest.mark.tui
async def test_missing_signin_error_exits_cleanly_and_preserves_error(tmp_path: Path) -> None:
    settings = PySettings(
        workspace=tmp_path, model="openai-codex:gpt-6.3-astra", enabled_plugins=()
    )

    async def failing_loader() -> tuple[AgentRuntime, PySettings, PluginRegistry]:
        msg = "No Codex CLI credentials found. Run `codex login` first."
        raise UserError(msg)

    app = PyApp(DeferredRuntime(failing_loader), settings)
    async with app.run_test(size=(100, 32)) as pilot:
        await asyncio.wait_for(app._startup.wait(), timeout=5.0)
        await pilot.pause()

    assert isinstance(app.startup_error, UserError)
    assert "codex login" in str(app.startup_error)


def test_cli_missing_signin_error_reports_stderr_and_exit_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PY_HOME", str(home / ".py"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    for key in list(os.environ):
        if any(tok in key for tok in ("OPENAI", "ANTHROPIC", "GEMINI", "GOOGLE", "XAI", "CODEX")):
            monkeypatch.delenv(key, raising=False)

    ws = tmp_path / "ws"
    ws.mkdir()

    def _run_headless_app(app: PyApp) -> str | None:
        async def _drive() -> str | None:
            async with app.run_test(size=(100, 32)) as pilot:
                await asyncio.wait_for(app._startup.wait(), timeout=10.0)
                await pilot.pause()
            return app.return_value

        return asyncio.run(_drive())

    monkeypatch.setattr(PyApp, "run", _run_headless_app)
    rc = main(["-w", str(ws), "--no-trust"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "Error:" in captured.err
    assert "codex login" in captured.err


def test_trust_prompt_still_runs_before_deferred_tui_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".py").mkdir()
    (tmp_path / ".py/config.toml").write_text('theme = "local"', encoding="utf-8")
    events: list[str] = []

    def fake_ask(workspace: Path, resources: tuple[str, ...]) -> TrustChoice:
        _ = workspace, resources
        events.append("trust")
        return TrustChoice.SKIP

    def fake_launch(args, settings) -> int:
        _ = args
        events.append(f"launch:trusted={settings.project_trusted}:theme={settings.theme}")
        return 0

    monkeypatch.setattr("py_agent.bootstrap.cli.interactive_startup", lambda _: True)
    monkeypatch.setattr("py_agent.bootstrap.cli.ask_local_trust", fake_ask)
    monkeypatch.setattr("py_agent.bootstrap.cli.run_deferred_local_tui", fake_launch)

    rc = main(["-w", str(tmp_path)])
    assert rc == 0
    assert events == ["trust", "launch:trusted=False:theme=tokyo-night"]
    assert load_settings(workspace=tmp_path, project_trusted=False).theme == "tokyo-night"


@pytest.mark.tui
async def test_early_quit_after_runtime_enter_exits_on_same_loop(tmp_path: Path) -> None:
    entered_loops: list[asyncio.AbstractEventLoop] = []
    exited_loops: list[asyncio.AbstractEventLoop] = []
    block_hydration = asyncio.Event()
    entered_signal = asyncio.Event()
    runtime, settings, plugins = _make_local_runtime(tmp_path, [])

    orig_enter = runtime.__aenter__
    orig_exit = runtime.__aexit__
    orig_list_models = runtime.catalog.list_models

    async def tracked_enter():
        entered_loops.append(asyncio.get_running_loop())
        res = await orig_enter()
        entered_signal.set()
        return res

    async def tracked_exit(*args):
        exited_loops.append(asyncio.get_running_loop())
        return await orig_exit(*args)

    async def slow_list_models():
        await block_hydration.wait()
        return await orig_list_models()

    runtime.__aenter__ = tracked_enter  # type: ignore[method-assign]
    runtime.__aexit__ = tracked_exit  # type: ignore[method-assign]
    runtime.catalog.list_models = slow_list_models  # type: ignore[method-assign]

    async def loader() -> tuple[AgentRuntime, PySettings, PluginRegistry]:
        return runtime, settings, plugins

    app = PyApp(DeferredRuntime(loader), settings)
    async with app.run_test(size=(100, 32)) as pilot:
        await asyncio.wait_for(entered_signal.wait(), timeout=5.0)
        # Double Ctrl+C while hydration is still blocked after runtime.__aenter__
        await pilot.press("ctrl+c")
        await pilot.press("ctrl+c")
        await pilot.pause()

    assert len(entered_loops) == 1
    assert len(exited_loops) == 1
    assert entered_loops[0] is exited_loops[0]


@pytest.mark.tui
async def test_early_bang_shell_runs_before_runtime_boot_finishes(tmp_path: Path) -> None:
    release = asyncio.Event()
    settings = PySettings(workspace=tmp_path, model="test", enabled_plugins=())

    async def loader() -> tuple[AgentRuntime, PySettings, PluginRegistry]:
        await release.wait()
        return _make_local_runtime(tmp_path, [])

    app = PyApp(DeferredRuntime(loader), settings)
    async with app.run_test(size=(100, 32)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("!echo PREBOOT_SHELL_OK")
        await pilot.press("enter")
        await pilot.pause()
        await app._bang.wait_all()
        assert not app._startup.is_ready
        assert "PREBOOT_SHELL_OK" in app._bang.prepend_to_prompt("follow")
        release.set()
        assert await app._startup.wait()


def test_fresh_cli_boot_delivers_ready_session_and_resume_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def drive(app: PyApp) -> str | None:
        async def ready() -> str | None:
            async with app.run_test(size=(100, 30)) as pilot:
                assert await asyncio.wait_for(app._startup.wait(), timeout=5)
                await pilot.pause()
                session_id = app._turn_state.session_id
                assert session_id
                app.exit(session_id)
            return app.return_value

        return asyncio.run(ready())

    monkeypatch.setattr(PyApp, "run", drive)
    assert main(["-m", "test", "-w", str(tmp_path), "--no-trust"]) == 0
    assert "py " in capsys.readouterr().out


@pytest.mark.tui
async def test_preboot_shortcuts_and_commands_remain_responsive(tmp_path: Path) -> None:
    boot = asyncio.Event()
    settings = PySettings(
        workspace=tmp_path, enabled_plugins=(), model="test", reasoning_effort=True
    )

    async def load():
        await boot.wait()
        return _make_local_runtime(tmp_path, [])

    app = PyApp(DeferredRuntime(load), settings)
    async with app.run_test(size=(100, 30)) as pilot:
        assert app._state.reasoning_label == "medium"
        with pytest.raises(RuntimeError, match="still starting"):
            _ = app.runtime
        with pytest.raises(RuntimeError, match="before runtime"):
            app._extensions.configure(None, settings)
        initial = app._state.tools_expanded, app._state.thinking_collapsed
        await pilot.press("ctrl+o", "ctrl+t", "escape")
        assert app._state.tools_expanded != initial[0]
        assert app._state.thinking_collapsed != initial[1]
        await app.action_shortcut("page_up")
        await app.action_shortcut("reasoning")
        app._on_composer_copy_last()
        await app._on_composer_dequeue()
        app.run_palette_command("/help")
        await pilot.press("x")
        assert app.query_one(Composer).text == "x"
        assert not app._startup.is_ready
        boot.set()
        assert await asyncio.wait_for(app._startup.wait(), timeout=5)
        await pilot.pause()
        assert app.query_one(Composer).text == "x"


@pytest.mark.tui
async def test_palette_exit_cancels_boot_even_if_loader_returns(tmp_path: Path) -> None:
    started = asyncio.Event()
    runtime, settings, plugins = _make_local_runtime(tmp_path, [])

    async def load():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return runtime, settings, plugins

    app = PyApp(DeferredRuntime(load), settings)
    async with app.run_test(size=(100, 30)) as pilot:
        await asyncio.wait_for(started.wait(), timeout=2)
        app.run_palette_command("/quit")
        await pilot.pause()
    assert app._runtime is None
    assert not app._startup.runtime_entered


@pytest.mark.tui
async def test_exit_cancels_turn_before_releasing_runtime(tmp_path: Path) -> None:
    busy, stopped = asyncio.Event(), asyncio.Event()

    class Busy(LocalRuntime):
        async def run_stream(self, request: RunRequest, /) -> AsyncIterator[BaseEvent]:
            try:
                yield RunStartedEvent(thread_id=request.thread_id, run_id="active")
                busy.set()
                await asyncio.Event().wait()
            finally:
                stopped.set()

    settings = PySettings(workspace=tmp_path, enabled_plugins=(), model="test")
    runtime = Busy(settings)
    app = PyApp(runtime, settings)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.press("x", "enter")
        await asyncio.wait_for(busy.wait(), timeout=2)
        await pilot.press("ctrl+c", "ctrl+c")
    assert stopped.is_set()
    assert app._active_task is not None
    assert app._active_task.done()
    assert app._active_task.exception() is None
    assert not app._startup.runtime_entered


def test_codex_preload_imports_the_selected_adapter_without_a_client(tmp_path: Path) -> None:
    code = """
import sys
from py_agent.bootstrap.local_startup import _preload_local_runtime_modules
_preload_local_runtime_modules("test")
assert "pydantic_ai.models.openai_codex" not in sys.modules
_preload_local_runtime_modules("chatgpt:gpt-6.3-astra")
assert "pydantic_ai.models.openai_codex" in sys.modules
assert "openai" in sys.modules
"""
    env = dict(os.environ, PY_HOME=str(tmp_path / "home"), CODEX_HOME=str(tmp_path / "codex"))
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
    assert not (tmp_path / "codex").exists()
    _preload_local_runtime_modules("openai-codex:gpt-6.3-astra")


@pytest.mark.tui
async def test_unmount_joins_a_loader_that_is_still_running(tmp_path: Path) -> None:
    started, cleaned = asyncio.Event(), asyncio.Event()
    settings = PySettings(workspace=tmp_path, model="test", enabled_plugins=())

    async def load():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            cleaned.set()
        return _make_local_runtime(tmp_path, [])

    app = PyApp(DeferredRuntime(load), settings)
    async with app.run_test(size=(100, 30)):
        await asyncio.wait_for(started.wait(), timeout=2)
        await asyncio.wait_for(app._startup.unmount(None), timeout=2)
        assert cleaned.is_set()
        assert not await app._startup.wait()
        assert app._runtime is None
