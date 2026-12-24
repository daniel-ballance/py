"""Regression tests for background compaction prefix matching across rewrites and clearing."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from ag_ui.core import ActivitySnapshotEvent, EventType
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, CompactionRequest, CompactionResult
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.step_persistence import InMemoryStepStore, StepStore

from py_agent._shims.pydantic_ai_harness.code_mode_output import PlainCodeOutput
from py_agent.config import PySettings
from py_agent.core.agent import context
from py_agent.core.agent.context import SessionCompaction, build_compaction_capability
from py_agent.core.agent.native_history import restore_history, restore_transcript
from py_agent.core.session import LocalRuntime, create_step_store, load_thread_history
from py_agent.plugins import PluginRegistry, PyPlugin
from py_agent.plugins.builtin import resolve_registry
from py_agent.protocol import BackgroundCompactionStats, RunRequest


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
    return PySettings(workspace=tmp_path, enabled_plugins=("background_compaction",))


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
        self.compact_inputs: list[list[ModelMessage]] = []

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        assert request_context.messages
        self.calls.append(instructions)
        self.compact_inputs.append(list(request_context.messages))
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


def _run_code_returns(messages: Sequence[ModelMessage]) -> list[object]:
    return [
        part.content
        for msg in messages
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == "run_code"
    ]


async def _archived_run_code_returns(store: StepStore) -> list[object]:
    returns: list[object] = []
    for run in await store.list_runs():
        if not run.run_id.startswith("py-context-"):
            continue
        snapshot = await store.latest_snapshot(run_id=run.run_id)
        if snapshot is not None:
            returns.extend(_run_code_returns(snapshot.messages))
    return returns


async def _assert_adopted_history(
    runtime: LocalRuntime,
    store: StepStore,
    expected_prompts: list[str],
    *,
    envelopes: list[object] | None = None,
    cleared_first: bool = False,
) -> list[ModelMessage]:
    history = await load_thread_history(store, "chat")
    assert history is not None
    expanded = await restore_history(store, history, _Foreign(stream_function=_answer))
    assert [
        p.content for m in expanded for p in m.parts if isinstance(p, UserPromptPart)
    ] == expected_prompts
    if envelopes is not None:
        restored = await restore_transcript(store, history)
        assert _run_code_returns(restored) == envelopes
        expected_expanded = (
            ["[compacted tool result]", *envelopes[1:]] if cleared_first else envelopes
        )
        assert _run_code_returns(expanded) == expected_expanded
    snapshot = await runtime.load_messages_snapshot("chat")
    assert [m.content for m in snapshot.messages if m.role == "user"] == expected_prompts
    return history


def _clearing_envelopes(mode: str) -> list[object]:
    return [
        {"output": "x" * 12000 + "\n"},
        *({"output": f"{n}\n"} for n in range(2, 7 if mode == "mid_run" else 6)),
    ]


class _RequestEdit(AbstractCapability[None]):
    def __init__(self, transform: Callable[[list[ModelMessage]], list[ModelMessage]]) -> None:
        self._transform = transform

    async def prepare_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        _ = ctx
        return replace(request_context, messages=self._transform(list(request_context.messages)))


class _TailPlugin(PyPlugin):
    name = "tail_reminder"

    def agent_capabilities(self, ctx: object) -> list[AbstractCapability[None]]:
        _ = ctx
        reminder = ModelRequest(parts=[UserPromptPart("REQUEST-ONLY TAIL REMINDER")])
        return [_RequestEdit(lambda msgs: [*msgs, reminder] if len(msgs) >= 7 else msgs)]


def _adoption_env(tmp_path: Path, mode: str) -> tuple[PySettings, PluginRegistry | None]:
    tail = mode == "mid_run_tail_reminder"
    enabled = ("background_compaction", "tail_reminder") if tail else ("background_compaction",)
    settings = PySettings(workspace=tmp_path, enabled_plugins=enabled)
    plugins = (
        PluginRegistry([*resolve_registry(settings, None).plugins, _TailPlugin()]) if tail else None
    )
    return settings, plugins


@pytest.mark.parametrize("mode", ["between_turns", "mid_run", "mid_run_tail_reminder"])
async def test_print_only_run_code_adopts_prepared_summary(
    tmp_path: Path, estimate: _Estimate, mode: str
) -> None:
    mid_run = mode != "between_turns"
    settings, plugins = _adoption_env(tmp_path, mode)
    model = _Native()
    store = create_step_store(settings)
    steps = 0

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal steps
        steps += 1
        if steps == 1:
            yield {0: DeltaToolCall(name="run_code", json_args='{"code":"print(77)"}')}
        elif mid_run and steps == 2:
            yield {0: DeltaToolCall(name="run_code", json_args='{"code":"print(88)"}')}
        elif mid_run and steps == 3:
            estimate.request = 800
            yield {0: DeltaToolCall(name="run_code", json_args='{"code":"print(99)"}')}
        elif mid_run and steps == 4:
            await _wait(runtime, "ready")
            estimate.request = 900
            yield {0: DeltaToolCall(name="run_code", json_args='{"code":"print(100)"}')}
        else:
            if not mid_run and steps == 2:
                estimate.idle = 800
            yield "reply"

    model.stream_function = stream
    async with LocalRuntime(settings, model=model, step_store=store, plugins=plugins) as runtime:
        first_events = await _turn(runtime, "run print")
        if not mid_run:
            await _wait(runtime, "ready")
            estimate.request = 900
            events = await _turn(runtime, "adopt")
            expected_prompts = ["run print", "adopt"]
        else:
            events = first_events
            expected_prompts = ["run print"]
        assert events[-1] == {"status": "finished", "handler": "native", "background": True}
        assert _stats(runtime).applied == 1
        assert _stats(runtime).discarded == 0
        assert model.calls == [None]
        assert _run_code_returns(model.compact_inputs[0]) == ["77\n"]
        assert await _archived_run_code_returns(store) == [{"output": "77\n"}]
        expected_returns: list[object] = [{"output": "77\n"}]
        if mid_run:
            expected_returns.extend([{"output": "88\n"}, {"output": "99\n"}, {"output": "100\n"}])
        history = await _assert_adopted_history(
            runtime, store, expected_prompts, envelopes=expected_returns
        )
        if mid_run:
            assert _run_code_returns(history) == expected_returns[1:]


def _run_code_returns(messages: Sequence[ModelMessage]) -> list[object]:
    return [
        part.content
        for msg in messages
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == "run_code"
    ]


async def _archived_run_code_returns(store: StepStore) -> list[object]:
    returns: list[object] = []
    for run in await store.list_runs():
        if not run.run_id.startswith("py-context-"):
            continue
        snapshot = await store.latest_snapshot(run_id=run.run_id)
        if snapshot is not None:
            returns.extend(_run_code_returns(snapshot.messages))
    return returns


async def _assert_adopted_history(
    runtime: LocalRuntime,
    store: StepStore,
    expected_prompts: list[str],
    *,
    envelopes: list[object] | None = None,
    cleared_first: bool = False,
) -> list[ModelMessage]:
    history = await load_thread_history(store, "chat")
    assert history is not None
    expanded = await restore_history(store, history, _Foreign(stream_function=_answer))
    assert [
        p.content for m in expanded for p in m.parts if isinstance(p, UserPromptPart)
    ] == expected_prompts
    if envelopes is not None:
        restored = await restore_transcript(store, history)
        assert _run_code_returns(restored) == envelopes
        expected_expanded = (
            ["[compacted tool result]", *envelopes[1:]] if cleared_first else envelopes
        )
        assert _run_code_returns(expanded) == expected_expanded
    snapshot = await runtime.load_messages_snapshot("chat")
    assert [m.content for m in snapshot.messages if m.role == "user"] == expected_prompts
    return history


def _clearing_envelopes(mode: str) -> list[object]:
    return [
        {"output": "x" * 12000 + "\n"},
        *({"output": f"{n}\n"} for n in range(2, 7 if mode == "mid_run" else 6)),
    ]


@pytest.mark.parametrize("mode", ["between_turns", "mid_run"])
@pytest.mark.parametrize("print_only", [False, True])
async def test_same_turn_tool_clearing_adopts_prepared_summary(
    settings: PySettings, estimate: _Estimate, mode: str, *, print_only: bool
) -> None:
    model = _Native()
    store = create_step_store(settings)
    steps = 0

    def code_for(expr: str) -> str:
        return json.dumps({"code": f"print({expr})" if print_only else expr})

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal steps
        steps += 1
        if steps == 1:
            yield {0: DeltaToolCall(name="run_code", json_args=code_for("'x' * 12000"))}
        elif steps in (2, 3):
            yield {0: DeltaToolCall(name="run_code", json_args=code_for(str(steps)))}
        elif steps == 4:
            estimate.request = 750
            yield {0: DeltaToolCall(name="run_code", json_args=code_for("4"))}
        elif steps == 5:
            estimate.request = 800 if mode == "mid_run" else 100
            yield {0: DeltaToolCall(name="run_code", json_args=code_for("5"))}
        elif steps == 6:
            if mode == "mid_run":
                await _wait(runtime, "ready")
                estimate.request = 900
                yield {0: DeltaToolCall(name="run_code", json_args=code_for("6"))}
            else:
                estimate.idle = 800
                yield "done1"
        else:
            yield "done"

    model.stream_function = stream
    async with LocalRuntime(settings, model=model, step_store=store) as runtime:
        first_events = await _turn(runtime, "heavy turn")
        assert {"status": "finished", "handler": "clear_tool_results"} in first_events
        if mode == "between_turns":
            await _wait(runtime, "ready")
            estimate.request = 900
            events = await _turn(runtime, "next turn")
            expected_prompts = ["heavy turn", "next turn"]
        else:
            events = first_events
            expected_prompts = ["heavy turn"]
        assert events[-1] == {"status": "finished", "handler": "native", "background": True}
        assert _stats(runtime).applied == 1
        assert _stats(runtime).discarded == 0
        assert model.calls == [None]
        await _assert_adopted_history(
            runtime,
            store,
            expected_prompts,
            envelopes=_clearing_envelopes(mode) if print_only else None,
            cleared_first=True,
        )


async def test_same_turn_tool_clearing_adopts_portable_summary_mid_run(
    settings: PySettings, estimate: _Estimate
) -> None:
    calls: list[int] = []

    def summarize(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        calls.append(len(messages))
        return ModelResponse(parts=[TextPart("portable summary")])

    steps = 0

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal steps
        steps += 1
        if steps == 1:
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": "'x' * 12000"}))}
        elif steps in (2, 3):
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": str(steps)}))}
        elif steps == 4:
            estimate.request = 750
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": "'a ' * 400"}))}
        elif steps == 5:
            estimate.request = 800
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": "'b ' * 400"}))}
        elif steps == 6:
            await _wait(runtime, "ready")
            estimate.request = 900
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": "6"}))}
        else:
            yield "done"

    model = FunctionModel(
        summarize, stream_function=stream, profile=ModelProfile(context_window=1000)
    )
    async with LocalRuntime(settings, model=model) as runtime:
        events = await _turn(runtime, "heavy portable turn")
        assert {"status": "finished", "handler": "clear_tool_results"} in events
        assert events[-1] == {"status": "finished", "handler": "summarizing", "background": True}
        assert _stats(runtime).applied == 1
        assert _stats(runtime).discarded == 0
        assert len(calls) == 1


async def test_print_only_run_code_adopts_portable_summary_preserves_envelopes(
    settings: PySettings, estimate: _Estimate
) -> None:
    summarizer_inputs: list[list[ModelMessage]] = []

    def summarize(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        summarizer_inputs.append(list(messages))
        return ModelResponse(parts=[TextPart("portable summary")])

    steps = 0

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal steps
        steps += 1
        if steps == 1:
            yield {
                0: DeltaToolCall(
                    name="run_code", json_args=json.dumps({"code": "print('a ' * 400)"})
                )
            }
        elif steps == 2:
            yield {
                0: DeltaToolCall(
                    name="run_code", json_args=json.dumps({"code": "print('b ' * 400)"})
                )
            }
        elif steps == 3:
            estimate.request = 800
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": "print(3)"}))}
        elif steps == 4:
            await _wait(runtime, "ready")
            estimate.request = 900
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": "print(4)"}))}
        else:
            yield "done"

    store = create_step_store(settings)
    model = FunctionModel(
        summarize, stream_function=stream, profile=ModelProfile(context_window=1000)
    )
    async with LocalRuntime(settings, model=model, step_store=store) as runtime:
        events = await _turn(runtime, "portable print turn")
        assert events[-1] == {"status": "finished", "handler": "summarizing", "background": True}
        assert _stats(runtime).applied == 1
        assert _stats(runtime).discarded == 0
        assert len(summarizer_inputs) == 1
        assert "a a a" in str(summarizer_inputs[0])
        assert '{"output":' not in str(summarizer_inputs[0])
        archived = await _archived_run_code_returns(store)
        assert archived
        assert all(isinstance(item, dict) and set(item) == {"output"} for item in archived)
        history = await load_thread_history(store, "chat")
        assert history is not None
        restored = await restore_transcript(store, history)
        assert _run_code_returns(restored) == [
            {"output": "a " * 400 + "\n"},
            {"output": "b " * 400 + "\n"},
            {"output": "3\n"},
            {"output": "4\n"},
        ]


async def test_inline_native_compaction_archives_original_run_code_envelopes(
    tmp_path: Path, estimate: _Estimate
) -> None:
    seen_requests: list[list[ModelMessage]] = []

    async def stream(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        seen_requests.append(list(messages))
        if len(seen_requests) == 1:
            yield {0: DeltaToolCall(name="run_code", json_args='{"code":"print(77)"}')}
        else:
            yield "reply"

    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    store = create_step_store(settings)
    model = _Native()
    model.stream_function = stream
    async with LocalRuntime(settings, model=model, step_store=store) as runtime:
        assert not await _turn(runtime, "run print")
        estimate.request = 851
        events = await _turn(runtime, "compact now")
        assert events[-1] == {"status": "finished", "handler": "native"}
        assert _run_code_returns(seen_requests[1]) == ["77\n"]
        assert len(model.compact_inputs) == 1
        assert _run_code_returns(model.compact_inputs[0]) == ["77\n"]
        assert await _archived_run_code_returns(store) == [{"output": "77\n"}]
        await _assert_adopted_history(
            runtime, store, ["run print", "compact now"], envelopes=[{"output": "77\n"}]
        )


def run_code(code: str) -> str:
    return code


class _KeepTail(AbstractCapability[None]):
    def __init__(self, kept: int) -> None:
        self.kept = kept

    async def compact_history(
        self, ctx: RunContext[None], request: CompactionRequest
    ) -> CompactionResult:
        _ = ctx
        part = CompactionPart(content="sum", kind="summary")
        tail = request.messages[len(request.messages) - self.kept :] if self.kept else []
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), *tail],
            kept_from=1,
            part=part,
            handler="summarizing",
        )


async def _run_view_compaction(
    history: list[ModelMessage],
    hook: AbstractCapability[None],
    *,
    kept: int | None = None,
) -> tuple[InMemoryStepStore, list[ModelMessage]]:
    store = InMemoryStepStore()
    compactor = (
        build_compaction_capability(store)
        if kept is None
        else SessionCompaction(wrapped=_KeepTail(kept), extensions=(), store=store)
    )
    res = await Agent(
        _Native(), tools=[run_code], capabilities=[PlainCodeOutput(), hook, compactor]
    ).compact_history(list(history), reason="threshold")
    return store, res.all_messages()


async def test_request_only_insertion_and_deepcopy_match_compaction_view() -> None:
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("u0")]),
        ModelResponse(parts=[ToolCallPart("run_code", {"code": "print(1)"}, tool_call_id="c1")]),
        ModelRequest(parts=[ToolReturnPart("run_code", {"output": "1\n"}, tool_call_id="c1")]),
        ModelResponse(parts=[TextPart("r1")]),
        ModelRequest(parts=[UserPromptPart("u2")]),
    ]
    expected_parts = [m.parts for m in history]
    foreign = _Foreign(stream_function=_answer)
    reminder = ModelRequest(parts=[UserPromptPart("REQUEST-ONLY REMINDER")])
    insert_hook = _RequestEdit(lambda msgs: [*msgs[:3], reminder, *msgs[3:]])
    copy_hook = _RequestEdit(deepcopy)

    store_ins, compacted_ins = await _run_view_compaction(history, insert_hook)
    assert await _archived_run_code_returns(store_ins) == [{"output": "1\n"}]
    assert [m.parts for m in await restore_transcript(store_ins, compacted_ins)] == expected_parts
    assert [
        m.parts for m in await restore_history(store_ins, compacted_ins, foreign)
    ] == expected_parts

    store_split, compacted_split = await _run_view_compaction(history, insert_hook, kept=3)
    assert [
        m.parts for m in await restore_transcript(store_split, compacted_split)
    ] == expected_parts

    store_copy, compacted_copy = await _run_view_compaction(history, copy_hook)
    assert [m.parts for m in await restore_transcript(store_copy, compacted_copy)] == expected_parts
    assert [
        m.parts for m in await restore_history(store_copy, compacted_copy, foreign)
    ] == expected_parts

    store_all, compacted_all = await _run_view_compaction(history, copy_hook, kept=0)
    assert [m.parts for m in await restore_transcript(store_all, compacted_all)] == expected_parts
