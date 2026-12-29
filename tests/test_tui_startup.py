"""Deterministic tests for non-blocking TUI mount, staleness guards, and cancellation."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Self

from ag_ui.core import (
    AssistantMessage,
    BaseEvent,
    MessagesSnapshotEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
    UserMessage,
)
from textual.widgets import Input, OptionList

from py_agent.config import PySettings
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.boot.runtime import DeferredRuntime
from py_agent.interfaces.tui.modals.model_modal import ModelPickerModal
from py_agent.interfaces.tui.transcript.widgets import (
    AssistantMessageView,
    Composer,
    UserMessageCard,
    WelcomeBanner,
)
from py_agent.plugins import PluginRegistry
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
from tests.pilot_helpers import wait_for_screen


def _model(
    spec: str,
    *,
    levels: list[str] | None = None,
    fast_supported: bool | None = True,
    window: int | None = 200_000,
) -> ModelCatalogEntry:
    provider, _, model_id = spec.partition(":")
    return ModelCatalogEntry(
        spec=spec,
        provider=provider,
        model_id=model_id,
        reasoning_levels=levels if levels is not None else ["low", "high"],
        fast_supported=fast_supported,
        context_window=window,
    )


class _GatedCatalog:
    def __init__(self, *, cached: list[ModelCatalogEntry] | None) -> None:
        self._cached = cached
        self.models_gate = asyncio.Event()
        self.models_started = asyncio.Event()
        self.models_cancelled = asyncio.Event()
        self.paths_gate = asyncio.Event()
        self.paths_started = asyncio.Event()
        self.paths_cancelled = asyncio.Event()
        self.live_models: list[ModelCatalogEntry] = [_model("claude:a"), _model("claude:c")]
        self.paths: list[str] = ["AGENTS.md", "src/alpha.py"]
        self.model_calls = 0
        self.return_stale = False
        self.fail_models = False
        self.fail_paths = False
        self.reloaded = False

    def cached_models(self) -> list[ModelCatalogEntry] | None:
        return list(self._cached) if self._cached is not None else None

    async def list_models(self) -> list[ModelCatalogEntry]:
        self.model_calls += 1
        if self.reloaded:
            return [_model("reloaded:v2")]
        self.models_started.set()
        try:
            await self.models_gate.wait()
        except asyncio.CancelledError:
            self.models_cancelled.set()
            if not self.return_stale:
                raise
        if self.fail_models:
            msg = "discovery offline"
            raise OSError(msg)
        return list(self.live_models)

    async def workspace_paths(self, token: str | None = None) -> list[str]:
        _ = token
        if self.reloaded:
            return ["reloaded.py"]
        self.paths_started.set()
        try:
            await self.paths_gate.wait()
        except asyncio.CancelledError:
            self.paths_cancelled.set()
            if not self.return_stale:
                raise
        if self.fail_paths:
            msg = "workspace unavailable"
            raise LookupError(msg)
        return list(self.paths)

    async def rename_session(self, thread_id: str, label: str) -> SessionSummary:
        return SessionSummary(thread_id=thread_id, run_count=0, label=label)

    async def delete_session(self, thread_id: str) -> bool:
        _ = thread_id
        return True

    async def reload(self) -> ReloadSummary:
        self.reloaded = True
        return ReloadSummary(
            model="reloaded:v2",
            theme="tokyo-night",
            skills_count=0,
            agents_count=0,
            models_count=1,
            scoped_models=[],
            tool_names=[],
        )


class _GatedRuntime:
    def __init__(self, *, cached: list[ModelCatalogEntry] | None) -> None:
        self.catalog = _GatedCatalog(cached=cached)
        self.skills_gate = asyncio.Event()
        self.skills_started = asyncio.Event()
        self.skills_cancelled = asyncio.Event()
        self.sessions_gate = asyncio.Event()
        self.sessions_started = asyncio.Event()
        self.sessions_cancelled = asyncio.Event()
        self.fail_skills = False
        self.fail_sessions = False
        self.exited_after_cancel = False
        self.turns_run: list[str] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, _exc_type, _exc_val, _exc_tb, /) -> None:
        self.exited_after_cancel = (
            self.catalog.models_cancelled.is_set()
            and self.catalog.paths_cancelled.is_set()
            and self.skills_cancelled.is_set()
            and self.sessions_cancelled.is_set()
        )

    def session_info(self, thread_id: str) -> SessionInfo:
        model = "reloaded:v2" if self.catalog.reloaded else "claude:a"
        return SessionInfo(
            thread_id=thread_id,
            model=model,
            workspace="demo-workspace",
            skills_count=1,
            reasoning_effort="low",
            reasoning_levels=["low", "high"],
        )

    async def run_stream(self, request: RunRequest, /) -> AsyncIterator[BaseEvent]:
        self.turns_run.append(request.prompt)
        run_id = request.run_id or "run-1"
        yield RunStartedEvent(thread_id=request.thread_id, run_id=run_id)
        yield TextMessageStartEvent(message_id="m-1", role="assistant")
        yield TextMessageContentEvent(message_id="m-1", delta="reply-ok")
        yield TextMessageEndEvent(message_id="m-1")
        yield RunFinishedEvent(thread_id=request.thread_id, run_id=run_id)

    async def steer(self, thread_id: str, request: object) -> bool:
        _ = (thread_id, request)
        return False

    def cancel(self, thread_id: str) -> bool:
        _ = thread_id
        return False

    async def list_sessions(self) -> list[SessionSummary]:
        if self.catalog.reloaded:
            return [SessionSummary(thread_id="reloaded-thread", run_count=1, label="Reloaded")]
        self.sessions_started.set()
        try:
            await self.sessions_gate.wait()
        except asyncio.CancelledError:
            self.sessions_cancelled.set()
            if not self.catalog.return_stale:
                raise
        if self.fail_sessions:
            msg = "sessions unavailable"
            raise OSError(msg)
        return [SessionSummary(thread_id="prev-thread-1", run_count=2, label="Saved Work")]

    async def new_session(self) -> str:
        return "fresh-session"

    async def load_messages_snapshot(self, thread_id: str) -> MessagesSnapshotEvent:
        return MessagesSnapshotEvent(
            messages=[
                UserMessage(id="u-1", content=f"resumed-{thread_id}"),
                AssistantMessage(id="a-1", content="restored-answer"),
            ]
        )

    async def compact_session(self, thread_id: str, **_kwargs: object) -> CompactionSummary:
        return CompactionSummary(
            thread_id=thread_id,
            compacted=False,
            messages_before=0,
            messages_after=0,
            cleared_tool_returns=0,
        )

    async def fork_session(self, thread_id: str, **_kwargs: object) -> ForkResult:
        return ForkResult(
            thread_id="fork-1",
            parent_thread_id=thread_id,
            parent_run_id="run-1",
            message_count=0,
        )

    async def render_skill_prompt(self, skill_name: str, arguments: str = "") -> str:
        return f"skill:{skill_name} {arguments}".strip()

    def list_skills(self) -> list[str]:
        return ["deploy"]

    async def list_skill_summaries(self) -> list[SkillSummary]:
        if self.catalog.reloaded:
            return []
        self.skills_started.set()
        try:
            await self.skills_gate.wait()
        except asyncio.CancelledError:
            self.skills_cancelled.set()
            if not self.catalog.return_stale:
                raise
        if self.fail_skills:
            msg = "skills unavailable"
            raise OSError(msg)
        return [SkillSummary(name="deploy", description="Deploy release", user_invocable=True)]


async def test_composer_ready_and_input_preserved_while_catalogs_blocked(tmp_path: Path) -> None:
    runtime = _GatedRuntime(cached=[_model("claude:a"), _model("claude:b")])
    settings = PySettings(workspace=tmp_path, enabled_plugins=(), model="claude:a")
    app = PyApp(runtime, settings)

    async with app.run_test(size=(100, 30)) as pilot:
        composer = app.query_one("#composer", Composer)
        assert composer.has_focus is True
        assert [m.spec for m in app._state.models_cache] == ["claude:a", "claude:b"]

        await pilot.press("@", "a", "l")
        await pilot.pause()
        assert composer.text == "@al"
        assert app._slash_menu.is_open is False

        runtime.catalog.paths_gate.set()
        runtime.skills_gate.set()
        runtime.sessions_gate.set()
        runtime.catalog.models_gate.set()
        await pilot.pause()
        await pilot.pause()

        assert composer.text == "@al"
        assert app._slash_menu.is_open is True
        assert app._state.workspace_files == ["AGENTS.md", "src/alpha.py"]
        assert "AGENTS.md" in str(app.query_one("#welcome-banner", WelcomeBanner).render())
        assert any(s.command == "/skill:deploy" for s in app._slash_menu._all_specs)
        assert any(val == "prev-thread-1" for val, _ in app._slash_menu._arg_candidates["/resume"])
        assert [m.spec for m in app._state.models_cache] == ["claude:a", "claude:c"]


async def test_delayed_model_refresh_preserves_deliberate_user_choices(tmp_path: Path) -> None:
    runtime = _GatedRuntime(cached=[_model("claude:a"), _model("claude:b")])
    settings = PySettings(workspace=tmp_path, enabled_plugins=(), model="claude:a")
    app = PyApp(runtime, settings)

    async with app.run_test(size=(100, 30)) as pilot:
        await app._handle_slash_command("/model claude:b")
        app._state.reasoning_label = "high"
        app._state.fast_mode = True
        assert app._state.model == "claude:b"

        runtime.catalog.models_gate.set()
        await pilot.pause()
        await pilot.pause()

        assert app._state.model == "claude:b"
        assert app._state.reasoning_label == "high"
        assert app._state.fast_mode is True
        assert [m.spec for m in app._state.models_cache] == ["claude:a", "claude:c"]

        # When the selected model IS in a later refresh with retired controls, clamp cleanly.
        app._state.select("claude:a", app._stream, fast_mode=True)
        app._state.reasoning_label = "low"
        app._state.apply_models_catalog(
            [_model("claude:a", levels=["high"], fast_supported=False)],
            app._stream,
        )
        assert app._state.model == "claude:a"
        assert app._state.reasoning_label == "high"
        assert app._state.fast_mode is None


async def test_reload_cancels_and_invalidates_stale_mount_hydration(tmp_path: Path) -> None:
    runtime = _GatedRuntime(cached=[_model("claude:a")])
    settings = PySettings(workspace=tmp_path, enabled_plugins=(), model="claude:a")
    app = PyApp(runtime, settings)

    async with app.run_test(size=(100, 30)) as pilot:
        await asyncio.wait_for(runtime.catalog.models_started.wait(), timeout=2)
        await asyncio.wait_for(runtime.catalog.paths_started.wait(), timeout=2)

        await app._handle_slash_command("/reload")
        await pilot.pause()

        assert runtime.catalog.models_cancelled.is_set()
        assert runtime.catalog.paths_cancelled.is_set()
        assert [m.spec for m in app._state.models_cache] == ["reloaded:v2"]
        assert app._state.workspace_files == ["reloaded.py"]


async def test_resume_hydrates_transcript_and_runs_turn_while_discovery_blocked(
    tmp_path: Path,
) -> None:
    runtime = _GatedRuntime(cached=[_model("claude:a")])
    settings = PySettings(workspace=tmp_path, enabled_plugins=(), model="claude:a")
    app = PyApp(runtime, settings, thread_id="saved-1")

    async with app.run_test(size=(100, 30)) as pilot:
        composer = app.query_one("#composer", Composer)
        assert composer.has_focus is True
        users = list(app.query(UserMessageCard))
        assistants = list(app.query(AssistantMessageView))
        assert len(users) == 1
        assert len(assistants) == 1

        composer.load_text("hello while blocked")
        await pilot.press("enter")
        await pilot.pause()
        await pilot.pause()
        assert runtime.turns_run == ["hello while blocked"]


async def test_unmount_cancels_blocked_startup_tasks_before_runtime_exit(tmp_path: Path) -> None:
    runtime = _GatedRuntime(cached=[_model("claude:a")])
    settings = PySettings(workspace=tmp_path, enabled_plugins=(), model="claude:a")
    app = PyApp(runtime, settings)

    async with app.run_test(size=(100, 30)):
        await asyncio.wait_for(runtime.catalog.models_started.wait(), timeout=2)
        await asyncio.wait_for(runtime.catalog.paths_started.wait(), timeout=2)
        await asyncio.wait_for(runtime.skills_started.wait(), timeout=2)
        await asyncio.wait_for(runtime.sessions_started.wait(), timeout=2)

    assert runtime.exited_after_cancel is True


async def test_model_picker_coalesces_in_flight_discovery_and_errors_keep_cache(
    tmp_path: Path,
) -> None:
    runtime = _GatedRuntime(cached=[_model("claude:a")])
    settings = PySettings(workspace=tmp_path, enabled_plugins=(), model="claude:a")
    app = PyApp(runtime, settings)

    async with app.run_test(size=(100, 30)) as pilot:
        await asyncio.wait_for(runtime.catalog.models_started.wait(), timeout=2)
        picker_task = asyncio.create_task(app._modals.open_model_picker(""))
        await pilot.pause()
        assert runtime.catalog.model_calls == 1
        runtime.catalog.models_gate.set()
        await asyncio.wait_for(picker_task, timeout=2)
        await wait_for_screen(app, pilot, ModelPickerModal)
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        # A second /model open after mount discovery finishes fetches a fresh catalog.
        await app._modals.open_model_picker("")
        await pilot.pause()
        assert runtime.catalog.model_calls == 2
        assert isinstance(app.screen, ModelPickerModal)
        await pilot.press("escape")
        await pilot.pause()

    failing = _GatedRuntime(cached=[_model("claude:a")])
    failing.catalog.fail_models = True
    failing.catalog.fail_paths = True
    failing.fail_skills = True
    failing.fail_sessions = True
    failing_app = PyApp(failing, settings)
    async with failing_app.run_test(size=(100, 30)) as pilot:
        failing.catalog.models_gate.set()
        failing.catalog.paths_gate.set()
        failing.skills_gate.set()
        failing.sessions_gate.set()
        await pilot.pause()
        await pilot.pause()
        assert [m.spec for m in failing_app._state.models_cache] == ["claude:a"]
        # Empty live refresh also preserves an already-seeded cached catalog.
        failing_app._startup.catalogs._apply_models([])
        assert [m.spec for m in failing_app._state.models_cache] == ["claude:a"]


async def test_editable_picker_during_discovery_and_escape(tmp_path: Path) -> None:
    runtime = _GatedRuntime(cached=None)
    settings = PySettings(workspace=tmp_path, enabled_plugins=(), model="claude:a")
    app = PyApp(runtime, settings)
    async with app.run_test(size=(100, 30)) as pilot:
        await asyncio.wait_for(runtime.catalog.models_started.wait(), timeout=2)
        await pilot.press("ctrl+l")
        await wait_for_screen(app, pilot, ModelPickerModal)
        await pilot.pause()
        options = app.screen.query_one("#model-list", OptionList)
        assert "Loading models" in str(options.get_option_at_index(0).prompt)
        await pilot.press("escape")
        await pilot.pause()
        assert not runtime.catalog.models_cancelled.is_set()
        await app._handle_slash_command("/model")
        await pilot.press("c", "l", "a", "u", "d", "e", ":", "c")
        search = app.screen.query_one("#model-search", Input)
        assert search.value == "claude:c"
        runtime.catalog.models_gate.set()
        await pilot.pause()
        assert search.value == "claude:c"
        assert runtime.catalog.model_calls == 1
        await pilot.press("enter")
        await pilot.pause()
        assert app._state.model == "claude:c"


async def test_picker_retains_highlight_and_filter_on_refresh(tmp_path: Path) -> None:
    runtime = _GatedRuntime(cached=[_model("claude:a"), _model("claude:b")])
    runtime.catalog.live_models = [_model("claude:b"), _model("claude:c")]
    settings = PySettings(workspace=tmp_path, enabled_plugins=(), model="claude:a")
    app = PyApp(runtime, settings)
    async with app.run_test(size=(100, 30)) as pilot:
        await app._handle_slash_command("/model")
        await pilot.press("down")
        runtime.catalog.models_gate.set()
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert app._state.model == "claude:b"


async def test_picker_drops_unavailable_scope_and_fast_option(tmp_path: Path) -> None:
    runtime = _GatedRuntime(cached=[_model("claude:a"), _model("claude:b")])
    runtime.catalog.live_models = [_model("claude:a", fast_supported=False)]
    settings = PySettings(
        workspace=tmp_path, enabled_plugins=(), model="claude:a", scoped_models=("claude:b",)
    )
    app = PyApp(runtime, settings)
    async with app.run_test() as pilot:
        await pilot.press("ctrl+l", "ctrl+f", "tab")
        assert isinstance(app.screen, ModelPickerModal)
        assert app.screen._scoped_only
        runtime.catalog.models_gate.set()
        await pilot.pause()
        assert not app.screen._scoped_only
        await pilot.press("enter")
        await pilot.pause()
        assert app._state.model == "claude:a"
        assert app._state.fast_mode is None


async def test_picker_can_retry_after_failure_and_survive_invalidation(tmp_path: Path) -> None:
    runtime = _GatedRuntime(cached=[_model("claude:a")])
    settings = PySettings(workspace=tmp_path, enabled_plugins=(), model="claude:a")
    app = PyApp(runtime, settings)
    async with app.run_test() as pilot:
        await pilot.press("ctrl+l")
        await pilot.pause()
        await app._startup.catalogs.invalidate()
        await pilot.pause()
        assert runtime.catalog.models_cancelled.is_set()
        assert isinstance(app.screen, ModelPickerModal)
        await pilot.press("escape")
        runtime.catalog.fail_models = True
        runtime.catalog.models_gate.set()
        await pilot.press("ctrl+l")
        await pilot.pause()
        assert runtime.catalog.model_calls == 2
        assert isinstance(app.screen, ModelPickerModal)
        assert [m.spec for m in app.screen._visible] == ["claude:a"]
        await pilot.press("escape")
        runtime.catalog.fail_models = False
        await pilot.press("ctrl+l")
        await wait_for_screen(app, pilot, ModelPickerModal)
        await pilot.pause()
        assert [m.spec for m in app.screen._visible] == ["claude:a", "claude:c"]


async def test_late_results_from_catalogs_that_ignore_cancellation_are_discarded(
    tmp_path: Path,
) -> None:
    runtime = _GatedRuntime(cached=[_model("claude:b")])
    runtime.catalog.return_stale = True
    settings = PySettings(workspace=tmp_path, enabled_plugins=(), model="claude:b")
    app = PyApp(runtime, settings)
    async with app.run_test() as pilot:
        await pilot.pause()
        await app._startup.catalogs.invalidate()
        assert runtime.catalog.models_cancelled.is_set()
        assert runtime.catalog.paths_cancelled.is_set()
        assert runtime.skills_cancelled.is_set()
        assert runtime.sessions_cancelled.is_set()
        assert [entry.spec for entry in app._state.models_cache] == ["claude:b"]
        assert app._state.workspace_files == []
        assert not any(s.command == "/skill:deploy" for s in app._slash_menu._all_specs)
        assert app._slash_menu._arg_candidates.get("/resume", ()) == ()


async def test_uncached_model_selection_and_cycling_share_startup_discovery(tmp_path: Path) -> None:
    settings = PySettings(
        workspace=tmp_path, enabled_plugins=(), model="claude:a", scoped_models=()
    )
    for cycle in (False, True):
        runtime = _GatedRuntime(cached=None)
        app = PyApp(runtime, settings)
        async with app.run_test() as pilot:
            await asyncio.wait_for(runtime.catalog.models_started.wait(), timeout=2)
            lookup = (
                app._modals.cycle_model(delta=1)
                if cycle
                else app._handle_slash_command("/model claude:c")
            )
            pending = asyncio.create_task(lookup)
            await pilot.pause()
            assert not pending.done()
            assert app._state.model == "claude:a"
            runtime.catalog.models_gate.set()
            await asyncio.wait_for(pending, timeout=2)
            assert app._state.model == "claude:c"
            assert runtime.catalog.model_calls == 1


async def test_picker_accepts_filter_and_escape_before_runtime_then_selects(tmp_path: Path) -> None:
    runtime = _GatedRuntime(cached=[_model("claude:a")])
    settings = PySettings(workspace=tmp_path, enabled_plugins=(), model="claude:a")
    boot = asyncio.Event()

    async def load():
        await boot.wait()
        return runtime, settings, PluginRegistry()

    app = PyApp(DeferredRuntime(load), settings)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.press("d", "ctrl+l", "a")
        assert app.screen.query_one("#model-search", Input).value == "a"
        await pilot.press("escape")
        composer = app.query_one(Composer)
        assert composer.text == "d"
        assert app.focused is composer
        await pilot.press("ctrl+l", "c", "l", "a", "u", "d", "e", ":", "c")
        search = app.screen.query_one("#model-search", Input)
        assert search.value == "claude:c"
        boot.set()
        await asyncio.wait_for(runtime.catalog.models_started.wait(), timeout=2)
        await pilot.pause()
        assert search.value == "claude:c"
        assert app.focused is search
        runtime.catalog.models_gate.set()
        await pilot.pause()
        assert search.value == "claude:c"
        await pilot.press("enter")
        assert app._state.model == "claude:c"
        assert runtime.catalog.model_calls == 1
        assert composer.text == "d"
        assert app.focused is composer
