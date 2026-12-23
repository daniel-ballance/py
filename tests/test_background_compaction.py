"""Verify opt-in speculative compaction against the real Harness and session store."""

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
from ag_ui.core import ActivitySnapshotEvent, EventType
from pydantic import ValidationError
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionModelRequest, CompactionRequest
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.compaction import estimate_message_tokens
from pydantic_ai_harness.step_persistence import InMemoryStepStore

from py_agent.config import PySettings
from py_agent.core.agent import context
from py_agent.core.agent.native_history import archive_prefix, restore_history
from py_agent.core.session import LocalRuntime, create_step_store, load_thread_history
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.plugins import IndependentSessions
from py_agent.plugins.builtin import background_compaction_runner as runner
from py_agent.plugins.builtin.background_compaction import BackgroundCompaction, BackgroundOptions
from py_agent.protocol import BackgroundCompactionStats, RunRequest, SteerRequest
from py_agent.providers.claude import ClaudeModel
from py_agent.providers.google_ai import GoogleAIModel


@dataclass
class _Estimate:
    request: int = 100
    idle: int = 100

    def __call__(self, *_args: object, **kwargs: object) -> int:
        return self.request if "model_request_parameters" in kwargs else self.idle


@pytest.fixture
def estimate(monkeypatch: pytest.MonkeyPatch) -> _Estimate:
    value = _Estimate()
    monkeypatch.setattr(context, "estimate_context_tokens", value)
    return value


@pytest.fixture
def settings(tmp_path: Path) -> PySettings:
    return PySettings(
        workspace=tmp_path, enabled_plugins=("background_compaction",), project_trusted=True
    )


async def _answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield "reply"


class _Native(FunctionModel):
    def __init__(self) -> None:
        super().__init__(
            stream_function=_answer,
            profile=ModelProfile(
                context_window=1000,
                supports_compaction_on_demand=True,
                compaction_instructions="replaces_prompt",
            ),
        )
        self.calls: list[str | None] = []
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.block_first = False
        self.fail_first = False

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        assert request_context.messages
        self.calls.append(instructions)
        if len(self.calls) == 1:
            self.started.set()
            if self.block_first:
                try:
                    await asyncio.Event().wait()
                finally:
                    self.cancelled.set()
            if self.fail_first:
                msg = "worker failed"
                raise RuntimeError(msg)
        return ModelResponse(
            parts=[CompactionPart(provider_name=self.system, encrypted_content="prepared")],
            provider_name=self.system,
            usage=RequestUsage(input_tokens=654, output_tokens=12),
        )


class _Foreign(FunctionModel):
    @property
    def system(self) -> str:
        return "foreign"


async def _turn(runtime: LocalRuntime, prompt: str, thread: str = "chat") -> list[object]:
    async with asyncio.timeout(5):
        events = [
            event async for event in runtime.run_stream(RunRequest(thread_id=thread, prompt=prompt))
        ]
    assert events[-1].type == EventType.RUN_FINISHED, events[-1]
    return [
        event.content
        for event in events
        if isinstance(event, ActivitySnapshotEvent) and event.activity_type == "py.compaction"
    ]


def _stats(runtime: LocalRuntime, thread: str = "chat") -> BackgroundCompactionStats:
    stats = runtime.session_info(thread).background_compaction
    assert stats is not None
    return stats


async def _wait(runtime: LocalRuntime, state: str) -> BackgroundCompactionStats:
    async with asyncio.timeout(3):
        while True:
            stats = _stats(runtime)
            if stats.state == state:
                return stats
            assert stats.state == "preparing"
            await asyncio.sleep(0)


@pytest.mark.parametrize(
    "extra", [{}, {"enabled_plugins": ("background_compaction",), "no_plugins": True}]
)
async def test_disabled_keeps_inline_policy(
    tmp_path: Path, estimate: _Estimate, extra: dict
) -> None:
    model = _Native()
    async with LocalRuntime(PySettings(workspace=tmp_path, **extra), model=model) as runtime:
        assert runtime.session_info("chat").background_compaction is None
        estimate.request = 700
        assert not await _turn(runtime, "seed")
        estimate.request = 850
        assert await _turn(runtime, "clear") == [{"status": "started"}]
        assert not model.calls
        estimate.request = 851
        assert (await _turn(runtime, "compact"))[-1] == {"status": "finished", "handler": "native"}


@pytest.mark.parametrize(("clear", "prepare", "compact"), [(75, 80, 90), (80, 85, 95)])
async def test_thresholds_charge_once_and_archive_only_on_adoption(
    settings: PySettings, estimate: _Estimate, clear: int, prepare: int, compact: int
) -> None:
    if clear != 75:
        settings.plugins["background_compaction"] = {
            "clear_at": clear,
            "prepare_at": prepare,
            "compact_at": compact,
        }
    model = _Native()
    store = create_step_store(settings)
    async with LocalRuntime(settings, model=model, step_store=store) as runtime:
        estimate.request = clear * 10 - 1
        assert not await _turn(runtime, "original")
        estimate.request = clear * 10
        assert await _turn(runtime, "clearing") == [{"status": "started"}]
        assert _stats(runtime).state == "idle"
        estimate.request = prepare * 10
        await _turn(runtime, "prefetch")
        stats = await _wait(runtime, "ready")
        assert (stats.input_tokens, stats.output_tokens) == (654, 12)
        assert len(await store.list_runs()) == 3
        assert "prepared" not in str(await load_thread_history(store, "chat"))
        estimate.request = compact * 10 - 1
        await _turn(runtime, "intervening")
        assert _stats(runtime).state == "ready"
        estimate.request = estimate.idle = compact * 10
        assert (await _turn(runtime, "latest"))[-1] == {
            "status": "finished",
            "handler": "native",
            "background": True,
        }
        assert _stats(runtime).applied == 1
        assert _stats(runtime).state == "idle"
        assert model.calls == [None]
        history = await load_thread_history(store, "chat")
        assert history is not None
        assert "prepared" in str(history)
        assert "original" not in str(history)
        expanded = await restore_history(store, history, _Foreign(stream_function=_answer))
        prompts = [p.content for m in expanded for p in m.parts if isinstance(p, UserPromptPart)]
        assert prompts == ["original", "clearing", "prefetch", "intervening", "latest"]
        assert len(await store.list_runs()) == 6
        snapshot = await runtime.load_messages_snapshot("chat")
        assert [m.content for m in snapshot.messages if m.role == "user"] == prompts


@pytest.mark.parametrize(
    "options",
    [{"clear_at": 0}, {"prepare_at": 75}, {"compact_at": 79}, {"compact_at": 100}, {"other": 20}],
)
def test_invalid_thresholds_fail_at_construction(
    settings: PySettings, options: dict[str, int]
) -> None:
    settings.plugins["background_compaction"] = dict(options)
    with pytest.raises(ValidationError):
        LocalRuntime(settings, model=_Native())


@pytest.mark.parametrize("pending", [False, True])
async def test_idle_prepare_and_manual_focus(
    settings: PySettings, estimate: _Estimate, *, pending: bool
) -> None:
    model = _Native()
    model.block_first = pending
    async with LocalRuntime(settings, model=model) as runtime:
        estimate.idle = 800
        assert not await _turn(runtime, "seed")
        await asyncio.wait_for(model.started.wait(), 3)
        await _wait(runtime, "preparing" if pending else "ready")
        assert _stats(runtime, "other").state == "idle"
        result = await runtime.compact_session("chat", focus="keep decisions")
        assert result.compacted
        assert model.calls == [None, "keep decisions"]
        assert _stats(runtime).discarded == 1
        assert _stats(runtime).input_tokens == (0 if pending else 654)
        if pending:
            await asyncio.wait_for(model.cancelled.wait(), 3)


@pytest.mark.parametrize("fail", [False, True])
async def test_unavailable_candidate_never_blocks_foreground(
    settings: PySettings, estimate: _Estimate, *, fail: bool
) -> None:
    model = _Native()
    model.block_first = not fail
    model.fail_first = fail
    async with LocalRuntime(settings, model=model) as runtime:
        estimate.idle = 800
        await _turn(runtime, "seed")
        await _wait(runtime, "failed" if fail else "preparing")
        await asyncio.wait_for(model.started.wait(), timeout=2)
        estimate.request = 900
        assert (await _turn(runtime, "continue"))[-1] == {"status": "finished", "handler": "native"}
        assert model.calls == [None, None]
        assert _stats(runtime).applied == 0
        if not fail:
            assert model.cancelled.is_set()
            assert _stats(runtime).discarded == 1


@pytest.mark.parametrize("operation", ["shutdown", "delete", "reload"])
async def test_pending_work_is_cancelled(
    settings: PySettings, estimate: _Estimate, operation: str
) -> None:
    model = _Native()
    model.block_first = True
    async with LocalRuntime(settings, model=model) as runtime:
        estimate.idle = 800
        await _turn(runtime, "seed")
        await asyncio.wait_for(model.started.wait(), timeout=2)
        if operation == "delete":
            assert await runtime.catalog.delete_session("chat")
        elif operation == "reload":
            await runtime.catalog.reload()
        if operation != "shutdown":
            await asyncio.wait_for(model.cancelled.wait(), timeout=2)
    assert model.cancelled.is_set()


async def test_active_cutover_keeps_code_mode_pair(
    settings: PySettings, estimate: _Estimate
) -> None:
    await _active_cutover(settings, estimate, steer=False)


async def test_active_cutover_keeps_steering(settings: PySettings, estimate: _Estimate) -> None:
    await _active_cutover(settings, estimate, steer=True)


async def _active_cutover(settings: PySettings, estimate: _Estimate, *, steer: bool) -> None:
    model = _Native()
    seen = []

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        seen.append([part.part_kind for msg in messages for part in msg.parts])
        if len(seen) == 2:
            await _wait(runtime, "ready")
            estimate.request = 900
            if steer:
                assert await runtime.steer("chat", SteerRequest(id="cue", prompt="recheck"))
            yield {0: DeltaToolCall(name="run_code", json_args='{"code":"print(77)"}')}
        else:
            yield "reply"

    model.stream_function = stream
    async with LocalRuntime(settings, model=model) as runtime:
        await _turn(runtime, "seed")
        estimate.request = 800
        await _turn(runtime, "use a tool")
        assert _stats(runtime).applied == 1
        expected = ["compaction", "user-prompt", "tool-call", "tool-return"]
        assert seen[-1] == expected + (["user-prompt"] if steer else [])
        replay = await runtime.load_messages_snapshot("chat")
        assert "seed" in str(replay)
        assert ("recheck" in str(replay)) is steer
        assert model.calls == [None]


def _request(model: Model, history: list[ModelMessage]) -> CompactionRequest:
    return CompactionRequest(
        reason="threshold",
        messages=[*history, ModelRequest(parts=[UserPromptPart("next")])],
        conversation_request=CompactionModelRequest(
            model=model, settings=None, parameters=ModelRequestParameters()
        ),
    )


@pytest.mark.parametrize("change", ["none", "prefix", "model", "focus", "short"])
async def test_portable_summary_requires_exact_prefix_and_same_model(change: str) -> None:
    def summary(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("portable summary")])

    profile = ModelProfile(context_window=16_000)
    model = FunctionModel(summary, profile=profile)
    worker = BackgroundCompaction(
        BackgroundOptions(), context.build_compaction_capability(speculative=True)
    )
    history: list[ModelMessage] = [
        m
        for t in range(5 if change == "short" else 20)
        for m in (
            ModelRequest(parts=[UserPromptPart(str(t))]),
            ModelResponse(parts=[TextPart("answer " * 100)]),
        )
    ]
    worker.offer("chat", model, history)
    await asyncio.wait_for(worker._jobs["chat"].task, timeout=3)
    request = _request(model, history)
    assert worker.stats("chat").state == ("idle" if change == "short" else "ready")
    if change == "prefix":
        request.messages[0] = ModelRequest(parts=[UserPromptPart("edited")])
    elif change == "model":
        request = _request(FunctionModel(summary, profile=profile), history)
    elif change == "focus":
        request.focus = "keep decisions"
    result = worker.take("chat", request)
    if change == "none":
        assert result is not None
        assert "portable summary" in str(result.messages[0])
        toks = estimate_message_tokens(history)
        cut = max(i for i in range(len(history)) if sum(toks[i:]) >= 1_600)
        assert sum(toks[cut:]) >= 1_600
        assert sum(toks[cut + 1 :]) < 1_600
        assert result.messages[1:] == request.messages[cut:]
        cap, store = context.build_compaction_capability(), InMemoryStepStore()
        man = await Agent(model, capabilities=[cap]).compact_history(list(history), reason="manual")
        aut = await Agent(model, capabilities=[cap]).compact_history(
            list(history), reason="threshold"
        )
        assert man.all_messages()[1:] == aut.all_messages()[1:] == result.messages[1:-1]
        assert not await store.list_runs()
        await archive_prefix(store, request.messages, result)
        assert len(await store.list_runs()) == 1
    else:
        assert result is None
    await worker.close()


@pytest.mark.parametrize("model_type", [ClaudeModel, GoogleAIModel])
async def test_provider_owns_a_fresh_cli_session(
    model_type: type[ClaudeModel | GoogleAIModel],
) -> None:
    serving = model_type("test-model", settings={"temperature": 0.1})
    assert isinstance(serving, IndependentSessions)
    async with serving.independent_session() as other:
        assert other is not serving
        assert other.provider is serving.provider
        assert other.model_name == serving.model_name
        assert other.settings == serving.settings
        assert other.profile == serving.profile


async def test_clear_before_prepare(settings: PySettings, estimate: _Estimate) -> None:
    model = _Native()
    steps = 0

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal steps
        steps += 1
        if steps == 6:
            estimate.request = 800
        if steps <= 6:
            yield {
                0: DeltaToolCall(
                    name="run_code", json_args=json.dumps({"code": f"print('a' * {6000 + steps})"})
                )
            }
        else:
            yield "done"

    model.stream_function = stream
    async with LocalRuntime(settings, model=model) as runtime:
        events = await _turn(runtime, "use tools")
        assert events[-1] == {"status": "finished", "handler": "clear_tool_results"}
        assert model.calls == []
        assert _stats(runtime).state == "idle"


async def test_custom_provider_session_and_remote_info(
    settings: PySettings, estimate: _Estimate
) -> None:
    worker = _Native()
    closed = asyncio.Event()

    class StatefulModel(_Native):
        @asynccontextmanager
        async def independent_session(self) -> AsyncGenerator[Model]:
            try:
                yield worker
            finally:
                closed.set()

    serving = StatefulModel()
    async with LocalRuntime(settings, model=serving) as runtime:
        transport = httpx2.ASGITransport(app=create_http_app(runtime))
        async with RemoteHttpRuntime("http://testserver", transport=transport) as client:
            estimate.idle = 800
            await _turn(runtime, "seed")
            await _wait(runtime, "ready")
            assert closed.is_set()
            assert worker.calls == [None]
            assert not serving.calls
            await client.catalog.refresh_session_info("chat")
            assert client.session_info("chat").background_compaction == _stats(runtime)
            estimate.request = 900
            await _turn(runtime, "continue")
            await client.catalog.refresh_session_info("chat")
            assert _stats(runtime).applied == 1
            assert client.session_info("chat").background_compaction == _stats(runtime)


async def test_switching_models_invalidates_ready_candidate(
    settings: PySettings, estimate: _Estimate, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = _Native()
    override = _Native()
    monkeypatch.setattr("py_agent.core.session.turn_models.infer_model", lambda _ref: override)
    async with LocalRuntime(settings, model=original) as runtime:
        estimate.idle = 800
        await _turn(runtime, "seed")
        await _wait(runtime, "ready")
        estimate.request = 900
        events = [
            event
            async for event in runtime.run_stream(
                RunRequest(thread_id="chat", prompt="switch", model_override="test")
            )
        ]
        assert events[-1].type == EventType.RUN_FINISHED
        assert _stats(runtime).discarded == 1
        assert override.calls == [None]
        assert original.calls == [None]


async def test_cancel_active_turn_drops_only_its_worker(
    settings: PySettings, estimate: _Estimate
) -> None:
    model = _Native()
    model.block_first = True
    gate = asyncio.Event()

    async def paused(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        if "pause here" in str(messages):
            await gate.wait()
        yield "ok"

    model.stream_function = paused
    async with LocalRuntime(settings, model=model) as runtime:
        await _turn(runtime, "seed")
        estimate.request = 800

        async def consume() -> None:
            async for _ in runtime.run_stream(RunRequest(thread_id="chat", prompt="pause here")):
                pass

        async with asyncio.timeout(5):
            task = asyncio.create_task(consume())
            await model.started.wait()
            estimate.idle = 800
            await _turn(runtime, "other conversation", "other")
            assert runtime.cancel("chat")
            gate.set()
            await task
            await model.cancelled.wait()
            assert _stats(runtime).state == "idle"
            assert _stats(runtime, "other").state == "ready"


async def test_escape_during_adoption_preserves_prior_history(
    settings: PySettings, estimate: _Estimate
) -> None:
    model = _Native()
    reached = asyncio.Event()

    async def paused(messages, info):
        if "cutover" in str(messages):
            reached.set()
            await asyncio.Event().wait()
        yield "done"

    model.stream_function = paused
    async with LocalRuntime(settings, model=model) as runtime:
        estimate.idle = 800
        await _turn(runtime, "early fact")
        await _wait(runtime, "ready")
        estimate.request = 900

        async def run():
            async for _ in runtime.run_stream(RunRequest(thread_id="chat", prompt="cutover")):
                pass

        async with asyncio.timeout(5):
            task = asyncio.create_task(run())
            await reached.wait()
            assert _stats(runtime).applied == 1
            assert runtime.cancel("chat")
            await task
            assert "early fact" in str(await runtime.load_messages_snapshot("chat"))


async def test_prepare_again_after_a_dense_portable_summary(
    settings: PySettings, estimate: _Estimate
) -> None:
    def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("short summary")])

    model = FunctionModel(
        summarize, stream_function=_answer, profile=ModelProfile(context_window=1000)
    )
    async with LocalRuntime(settings, model=model) as runtime:
        for n in range(11):
            await _turn(runtime, f"item {n} " + "detail " * 50)
        estimate.request = 850
        await _turn(runtime, "prepare")
        await _wait(runtime, "ready")
        estimate.request = 920
        estimate.idle = 850
        result = await _turn(runtime, "adopt")
        assert result[-1] == {"status": "finished", "handler": "summarizing", "background": True}
        assert (await _wait(runtime, "ready")).applied == 1
        result = await _turn(runtime, "adopt again")
        assert result[-1] == {"status": "finished", "handler": "summarizing", "background": True}
        assert _stats(runtime).applied == 2


async def test_incomplete_and_unattributed_summaries_are_never_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_source(*_args, **_kwargs):
        return SimpleNamespace(compactions=[SimpleNamespace(summarized=None)])

    monkeypatch.setattr(runner.Agent, "compact_history", no_source)
    model = _Native()
    worker = BackgroundCompaction(
        BackgroundOptions(), context.build_compaction_capability(speculative=True)
    )
    worker.offer("chat", model, [ModelResponse(parts=[TextPart("partial")], state="incomplete")])
    assert worker.stats("chat").state == "idle"
    worker.offer("chat", model, [ModelRequest(parts=[UserPromptPart("ready")])])
    assert worker.stats("chat").state == "preparing"
    await asyncio.wait_for(worker._jobs["chat"].task, timeout=3)
    assert worker.stats("chat").state == "idle"
    await worker.close()
