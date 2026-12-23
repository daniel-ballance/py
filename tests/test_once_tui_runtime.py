"""End-to-end Pilot + RemoteHttpRuntime, context isolation, terminal outcomes, and boot tests."""

import asyncio
import socket
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest
import uvicorn
from ag_ui.core import (
    ActivitySnapshotEvent,
    BaseEvent,
    CustomEvent,
    EventType,
    RunErrorEvent,
    ToolCallStartEvent,
)
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel as LocalModel
from pydantic_ai.profiles import ModelProfile

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.boot.runtime import DeferredRuntime
from py_agent.interfaces.tui.chrome.draft_override import DraftOverrideStrip
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.session.selection import clear_once, stage_once
from py_agent.interfaces.tui.session.turn_choice import BoundPrompt, TurnChoice
from py_agent.plugins import PluginContext, PluginRegistry, ProviderExtension, PyPlugin
from py_agent.protocol import (
    ACTIVITY_CONTEXT_USAGE,
    EVENT_RELOAD_REQUESTED,
    CompactionSummary,
    ModelCatalogEntry,
    ReloadRequest,
)
from tests.pilot_helpers import wait_until_idle


@dataclass(slots=True)
class _TraceRow:
    model_id: str
    thinking: object
    window: int | None


class _E2EProbePlugin(PyPlugin):
    name = "probe"

    def __init__(self, rows: list[_TraceRow]) -> None:
        self.rows = rows

    def provider(self, ctx: PluginContext) -> ProviderExtension:
        _ = ctx

        def resolve(model_id: str, _profile: str | None) -> Model:
            step = 0
            window = 128_000 if model_id == "review" else 64_000

            async def _stream(
                messages: list[ModelMessage], info: AgentInfo
            ) -> AsyncIterator[str | DeltaToolCalls]:
                nonlocal step
                self.rows.append(
                    _TraceRow(
                        model_id=model_id,
                        thinking=info.model_request_parameters.thinking,
                        window=window,
                    )
                )
                step += 1
                if model_id == "review" and step == 1 and len(messages) == 1:
                    yield {0: DeltaToolCall(name="run_code", json_args='{"code": "6 * 7"}')}
                    return
                yield f"done:{model_id}:{step}"

            def _req(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
                return ModelResponse(parts=[TextPart(f"compacted:{model_id}")])

            return FunctionModel(
                _req,
                stream_function=_stream,
                profile=ModelProfile(supports_thinking=True),
            )

        async def models(_refresh) -> list[ModelCatalogEntry]:
            return [
                ModelCatalogEntry(
                    spec="probe:daily",
                    model_id="daily",
                    provider="probe",
                    reasoning_levels=["low", "medium"],
                    context_window=64_000,
                ),
                ModelCatalogEntry(
                    spec="probe:review",
                    model_id="review",
                    provider="probe",
                    reasoning_levels=["low", "high"],
                    context_window=128_000,
                    fast_supported=True,
                ),
            ]

        return ProviderExtension(prefix="probe", resolve=resolve, models=models)


class _ReadyServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.ready = asyncio.Event()

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        self.ready.set()


@asynccontextmanager
async def _probe_http_server(tmp_path: Path, rows: list[_TraceRow]) -> AsyncGenerator[str]:
    settings = PySettings(
        workspace=tmp_path,
        model="probe:daily",
        reasoning_effort="medium",
        enabled_plugins=(),
        session_db=tmp_path / "sessions.db",
    )
    plugins = PluginRegistry()
    plugins.register(_E2EProbePlugin(rows))
    runtime = LocalRuntime(settings, plugins=plugins)
    async with runtime:
        await runtime.catalog.list_models()
        config = uvicorn.Config(
            create_http_app(runtime), host="127.0.0.1", port=0, log_level="error"
        )
        server = _ReadyServer(config)
        with config.bind_socket() as sock:
            port = sock.getsockname()[1]
            task = asyncio.create_task(server.serve(sockets=[sock]))
            await server.ready.wait()
            try:
                yield f"http://127.0.0.1:{port}"
            finally:
                server.should_exit = True
                await task


async def _wait_idle(app: PyApp, pilot) -> None:
    await wait_until_idle(app, pilot, max_wait=10.0)


@pytest.mark.tui
async def test_pilot_remote_http_picker_tool_run_and_default_followup(tmp_path: Path) -> None:
    rows: list[_TraceRow] = []
    async with _probe_http_server(tmp_path, rows) as url:
        client_settings = PySettings(
            workspace=tmp_path,
            model="probe:daily",
            reasoning_effort="medium",
            enabled_plugins=(),
        )
        app = PyApp(RemoteHttpRuntime(url), client_settings)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.press("ctrl+l")
            await pilot.pause()
            async with asyncio.timeout(5):
                while len(app._state.models_cache) < 2:
                    await pilot.pause()
            await pilot.press("down", "ctrl+g")
            await pilot.pause()
            assert app._state.pending_once is not None
            assert app._state.pending_once.spec == "probe:review"

            await app._handle_slash_command("/thinking")
            await pilot.pause()
            await pilot.press("down", "ctrl+g")
            await pilot.pause()
            assert app._state.pending_once.reasoning_label == "high"

            composer = app.query_one("#composer", Composer)
            composer.load_text("run tool with review")
            await pilot.press("enter")
            await _wait_idle(app, pilot)

            assert app._state.pending_once is None
            assert app._state.model == "probe:daily"
            assert app._state.reasoning_label == "medium"
            assert [(r.model_id, r.thinking) for r in rows] == [
                ("review", "high"),
                ("review", "high"),
            ]

            composer.load_text("ordinary follow up")
            await pilot.press("enter")
            await _wait_idle(app, pilot)
            assert rows[-1].model_id == "daily"
            assert rows[-1].thinking == "medium"


@pytest.mark.tui
async def test_one_shot_context_usage_isolation_and_ordinary_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = PySettings(
        workspace=tmp_path, model="probe:daily", reasoning_effort="medium", enabled_plugins=()
    )
    app = PyApp(LocalRuntime(settings, model=LocalModel()), settings)

    def _ctx_event(used: int, window: int, pct: int) -> ActivitySnapshotEvent:
        return ActivitySnapshotEvent(
            type=EventType.ACTIVITY_SNAPSHOT,
            message_id="m-ctx",
            activity_type=ACTIVITY_CONTEXT_USAGE,
            content={
                "used_tokens": used,
                "context_window": window,
                "percent": pct,
                "fraction": used / window,
            },
        )

    async with app.run_test(size=(90, 28)) as pilot:
        app._stream.context_fraction = 0.25
        app._stream.context_percent = 25
        app._stream.context_window_tokens = 64_000

        async def one_shot_stream(_req) -> AsyncIterator[BaseEvent]:
            yield _ctx_event(102_400, 128_000, 80)
            yield _ctx_event(32_000, 128_000, 25)

        monkeypatch.setattr(app.runtime, "run_stream", one_shot_stream)
        once = TurnChoice("probe:review", "high", use_once=True)
        await app._execute_turn(BoundPrompt("once prompt", once))
        await pilot.pause()

        assert app._stream.context_fraction == pytest.approx(0.25)
        assert app._stream.context_percent == 25
        assert app._stream.context_window_tokens == 64_000

        async def ordinary_stream(_req) -> AsyncIterator[BaseEvent]:
            yield _ctx_event(25_600, 64_000, 40)

        monkeypatch.setattr(app.runtime, "run_stream", ordinary_stream)
        await app._execute_turn(
            BoundPrompt("normal prompt", TurnChoice("probe:daily", "medium", use_once=False))
        )
        await pilot.pause()

        assert app._stream.context_fraction == pytest.approx(0.40)
        assert app._stream.context_percent == 40
        assert app._stream.context_window_tokens == 64_000


@pytest.mark.tui
@pytest.mark.parametrize(
    "outcome", ["success", "value_error", "runtime_error", "run_error", "cancel"]
)
async def test_terminal_outcomes_never_leak_once_to_next_prompt_or_compact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    settings = PySettings(
        workspace=tmp_path, model="probe:daily", reasoning_effort="medium", enabled_plugins=()
    )
    app = PyApp(LocalRuntime(settings, model=LocalModel()), settings)
    seen_requests = []
    compact_calls = []

    async def fake_stream(request) -> AsyncIterator[BaseEvent]:
        seen_requests.append(request)
        if len(seen_requests) == 1:
            if outcome == "value_error":
                msg = "Unsupported reasoning effort 'max'"
                raise ValueError(msg)
            if outcome == "runtime_error":
                msg = "backend crashed"
                raise RuntimeError(msg)
            if outcome == "cancel":
                raise asyncio.CancelledError
            if outcome == "run_error":
                yield RunErrorEvent(type=EventType.RUN_ERROR, message="server error")
                return
        if False:
            yield RunErrorEvent(type=EventType.RUN_ERROR, message="never")

    async def fake_compact(thread_id: str, *, focus=None, model_override=None, fast_mode=None):
        _ = focus
        compact_calls.append((thread_id, model_override, fast_mode))
        return CompactionSummary(
            thread_id=thread_id,
            messages_before=1,
            messages_after=1,
            cleared_tool_returns=0,
            compacted=False,
        )

    async with app.run_test(size=(90, 28)) as pilot:
        monkeypatch.setattr(app.runtime, "run_stream", fake_stream)
        monkeypatch.setattr(app.runtime, "compact_session", fake_compact)

        stage_once(app._state, "probe:review", reasoning_label="high", fast_mode=True)
        await app._start_prompt_turn("first", display_text="first")
        await wait_until_idle(app, pilot, max_wait=10.0, allow_cancelled=outcome == "cancel")
        if outcome == "cancel":
            assert app._active_task is not None
            assert app._active_task.cancelled()

        assert app._state.pending_once is None
        assert app._state.active_choice is None
        assert app._state.active_run_id is None
        assert seen_requests[0].model_override == "probe:review"

        stage_once(app._state, "probe:review", reasoning_label="high", fast_mode=True)
        await app._handle_slash_command("/compact")
        await pilot.pause()
        assert compact_calls[-1][1] == "probe:daily"
        assert compact_calls[-1][2] is None
        assert app._state.pending_once is not None

        clear_once(app._state)
        await app._start_prompt_turn("second", display_text="second")
        await _wait_idle(app, pilot)
        assert seen_requests[-1].model_override is None
        assert seen_requests[-1].fast_mode is None


@pytest.mark.tui
async def test_startup_prompt_and_self_reload_never_consume_pending_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = PySettings(workspace=tmp_path, model="probe:daily", enabled_plugins=())
    app = PyApp(LocalRuntime(settings, model=LocalModel()), settings)
    app.queue_startup_prompt("boot prompt")
    started: list[tuple[object, str]] = []

    async def capture_start(prompt, *, display_text: str, followup: bool = False, choice=None):
        _ = (followup, choice)
        started.append((prompt, display_text))

    monkeypatch.setattr(app, "_start_prompt_turn", capture_start)
    async with app.run_test(size=(90, 28)) as pilot:
        stage_once(app._state, "probe:review")
        await pilot.pause()
        assert len(started) == 1
        assert isinstance(started[0][0], BoundPrompt)
        assert started[0][0].choice.use_once is False
        assert app._state.pending_once is not None

        monkeypatch.setattr(app._modals, "perform_reload", lambda: _return_async(None))
        await app._modals._run_self_reload_continuation(
            ReloadRequest(mode="reload", continuation="continue work")
        )
        assert isinstance(started[-1][0], BoundPrompt)
        assert started[-1][0].choice.use_once is False
        assert app._state.pending_once is not None


@pytest.mark.tui
async def test_deferred_startup_preserves_early_submission_choice_and_preboot_clear_once(
    tmp_path: Path,
) -> None:
    release = asyncio.Event()
    seen_models: list[str | None] = []
    settings = PySettings(
        workspace=tmp_path,
        model="probe:daily",
        reasoning_effort="medium",
        enabled_plugins=(),
        session_db=tmp_path / ".py" / "sessions.db",
    )

    async def loader():
        await release.wait()
        rt = LocalRuntime(settings, model=LocalModel())
        orig = rt.run_stream

        async def spy_stream(req):
            seen_models.append(req.model_override)
            async for ev in orig(req):
                yield ev

        rt.run_stream = spy_stream
        return rt, settings, PluginRegistry()

    app = PyApp(DeferredRuntime(loader), settings)
    async with app.run_test(size=(90, 28)) as pilot:
        stage_once(app._state, "probe:review")
        app._refresh_status()
        assert app.query_one("#draft-override-strip", DraftOverrideStrip).display
        await pilot.press("alt+x")
        await pilot.pause()
        assert app._state.pending_once is None

        stage_once(app._state, "probe:review")
        await pilot.press("escape")
        await pilot.pause()
        assert app._state.pending_once is None

        composer = app.query_one("#composer", Composer)
        composer.load_text("early before switch")
        await pilot.press("enter")
        await pilot.pause()
        assert len(app._startup.pending) == 1

        app._state.model = "probe:switched"
        stage_once(app._state, "probe:other")
        release.set()
        assert await app._startup.wait()
        async with asyncio.timeout(5):
            while app._startup.pending or app._active_task is None:
                await pilot.pause()
        await _wait_idle(app, pilot)
        assert seen_models == [None]
        assert app._state.pending_once is not None
        assert app._state.pending_once.spec == "probe:other"


@pytest.mark.tui
async def test_turn_settles_interrupted_tool_card_and_dispatches_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = PySettings(workspace=tmp_path, model="probe:daily", enabled_plugins=())
    app = PyApp(LocalRuntime(settings, model=LocalModel()), settings)

    async def tool_then_cancel(_req) -> AsyncIterator[BaseEvent]:
        yield ToolCallStartEvent(
            type=EventType.TOOL_CALL_START,
            tool_call_id="tc-1",
            tool_call_name="shell",
        )
        raise asyncio.CancelledError

    reloads: list[ReloadRequest] = []

    async def emit_reload(_req) -> AsyncIterator[BaseEvent]:
        yield CustomEvent(
            type=EventType.CUSTOM,
            name=EVENT_RELOAD_REQUESTED,
            value={"mode": "reload", "continuation": "resume after reload"},
        )

    async with app.run_test(size=(90, 28)) as pilot:
        monkeypatch.setattr(app.runtime, "run_stream", tool_then_cancel)
        await app._execute_turn(
            BoundPrompt("cancel tool", TurnChoice("probe:review", "high", use_once=True))
        )
        await pilot.pause()

        monkeypatch.setattr(app.runtime, "run_stream", emit_reload)
        monkeypatch.setattr(app._modals, "schedule_self_reload", reloads.append)
        await app._execute_turn(
            BoundPrompt("trigger reload", TurnChoice("probe:daily", "medium", use_once=False))
        )
        await pilot.pause()
        assert len(reloads) == 1
        assert reloads[0].continuation == "resume after reload"


async def _return_async[T](value: T) -> T:
    return value
