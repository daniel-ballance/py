"""Verify window-aware recent-context token floors across portable compaction strategies."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest
from ag_ui.core import EventType
from pydantic_ai import Agent, ModelAPIError, RunContext
from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionModelRequest,
    CompactionRequest,
    CompactionResult,
)
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RequestUsage, RunUsage
from pydantic_ai_harness.compaction import (
    DEFAULT_CONTEXT_WINDOW,
    ClearToolResults,
    SlidingWindowCompaction,
    SummarizingCompaction,
    compact_now,
    estimate_context_tokens,
    estimate_message_tokens,
    pin,
)
from pydantic_ai_harness.step_persistence import InMemoryStepStore

from py_agent.config import DEFAULT_SYSTEM_INSTRUCTIONS, PySettings
from py_agent.core.agent.context import COMPACTED_TOOL_PLACEHOLDER, build_compaction_capability
from py_agent.core.agent.providers import ProviderBindings, _WindowModel
from py_agent.core.agent.recent_context import (
    MAX_RECENT_TOKENS,
    WindowedSliding,
    WindowedSummary,
    active_context_window,
    recent_token_floor,
)
from py_agent.core.session import LocalRuntime
from py_agent.plugins.builtin import builtin_registry
from py_agent.plugins.builtin.background_compaction import BackgroundCompaction, BackgroundOptions
from py_agent.protocol import RunRequest

_RUN_CODE_PARAMS = ModelRequestParameters(
    function_tools=[
        ToolDefinition(
            name="run_code",
            description="Run Python code inside the workspace sandbox.",
            parameters_json_schema={"type": "object", "properties": {"code": {"type": "string"}}},
        )
    ]
)


def _model(
    window: int | None, seen: list[str] | None = None, *, fail: bool = False
) -> FunctionModel:
    def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if seen is not None:
            seen.append(str(messages))
        if fail:
            raise ModelAPIError(model_name="test-summary", message="summary unavailable")
        return ModelResponse(parts=[TextPart("compact summary")])

    profile = ModelProfile(context_window=window) if window is not None else None
    return FunctionModel(respond, profile=profile)


def _req(
    messages: list[ModelMessage],
    model: Model,
    *,
    reason: Literal["threshold", "manual", "context_overflow"] = "threshold",
    focus: str | None = None,
) -> CompactionRequest:
    return CompactionRequest(
        reason=reason,
        focus=focus,
        messages=list(messages),
        conversation_request=CompactionModelRequest(
            model=model, settings=None, parameters=ModelRequestParameters()
        ),
    )


def _ctx(model: Model) -> RunContext[None]:
    return RunContext(deps=None, model=model, usage=RunUsage())


def _turns(count: int, *, words: int = 80, prefix: str = "t") -> list[ModelMessage]:
    return [
        msg
        for i in range(count)
        for msg in (
            ModelRequest(parts=[UserPromptPart(f"{prefix}-{i}")], run_id=f"r-{i}"),
            ModelResponse(parts=[TextPart(f"{prefix}-{i} " + "detail " * words)], run_id=f"r-{i}"),
        )
    ]


def _tool_turn(
    index: int,
    *,
    words: int = 120,
    calls: int = 1,
    steer: str | None = None,
    run_id: str | None = None,
) -> list[ModelMessage]:
    rid = run_id or f"run-{index}"
    tool_calls = [
        ToolCallPart("run_code", {"code": f"step({index}, {c})"}, tool_call_id=f"c-{index}-{c}")
        for c in range(calls)
    ]
    returns: list[ModelRequestPart] = [
        ToolReturnPart(
            "run_code", f"out-{index}-{c} " + "payload " * words, tool_call_id=f"c-{index}-{c}"
        )
        for c in range(calls)
    ]
    if steer is not None:
        returns.append(UserPromptPart(steer))
    return [
        ModelRequest(parts=[UserPromptPart(f"prompt-{index}")], run_id=rid),
        ModelResponse(parts=tool_calls, run_id=rid),
        ModelRequest(parts=returns, run_id=rid),
        ModelResponse(parts=[TextPart(f"done-{index}")], run_id=rid),
    ]


def _assert_balanced_tools(messages: list[ModelMessage]) -> set[str]:
    calls = [
        p.tool_call_id
        for m in messages
        if isinstance(m, ModelResponse)
        for p in m.parts
        if isinstance(p, ToolCallPart)
    ]
    returns = [
        p.tool_call_id
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart)
    ]
    assert calls == returns
    return set(calls)


def test_recent_token_floor_scales_with_window_and_clamps() -> None:
    cases = [
        (1, 1, 1),
        (1_000, 1_000, 100),
        (4_000, 4_000, 400),
        (8_000, 8_000, 800),
        (16_000, 16_000, 1_600),
        (32_000, 32_000, 3_200),
        (81_920, 81_920, MAX_RECENT_TOKENS),
        (128_000, 128_000, MAX_RECENT_TOKENS),
        (200_000, 200_000, MAX_RECENT_TOKENS),
        (1_000_000, 1_000_000, MAX_RECENT_TOKENS),
        (None, DEFAULT_CONTEXT_WINDOW, MAX_RECENT_TOKENS),
    ]
    for window, expected_window, expected_floor in cases:
        model = _model(window)
        assert active_context_window(model) == expected_window
        assert recent_token_floor(model) == expected_floor


async def test_active_request_model_controls_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    strategy = build_compaction_capability()
    history = _turns(40, words=180)
    m8, m32, m200 = _model(8_000), _model(32_000), _model(200_000)
    kept: list[int] = []
    for ctx_m, req_m, floor in ((m200, m8, 800), (m8, m32, 3_200), (m8, m200, 8_192)):
        res = await strategy.compact_history(_ctx(ctx_m), _req(history, req_m))
        assert res is not None
        tokens = sum(estimate_message_tokens(res.messages[1:]))
        assert tokens >= floor
        kept.append(tokens)
    assert kept[0] < kept[1] < kept[2]

    async def stream_ok(_m: list[ModelMessage], _i: AgentInfo) -> AsyncIterator[str]:
        yield "ok " * 60

    bg_sessions: list[Model] = []

    class _StatefulOverride(FunctionModel):
        @asynccontextmanager
        async def independent_session(self) -> AsyncGenerator[Model]:
            bg_sessions.append(child := _model(200_000))
            yield child

    inner = _StatefulOverride(
        lambda *_: ModelResponse(parts=[TextPart("override summary")]),
        stream_function=stream_ok,
        profile=ModelProfile(context_window=200_000),
    )
    monkeypatch.setattr("py_agent.core.agent.providers.resolve_model", lambda _s, **_k: inner)
    cfg = PySettings(
        workspace=tmp_path,
        no_plugins=True,
        model_overrides={"openai:tiny-win": {"context_window": 1_000}},
    )
    resolved = ProviderBindings(cfg, builtin_registry(cfg)).resolve("openai:tiny-win")
    assert isinstance(resolved, _WindowModel)
    assert recent_token_floor(resolved) == 100
    async with LocalRuntime(cfg, model=resolved) as runtime:
        for i in range(3):
            req = RunRequest(thread_id="ov", prompt=f"turn {i} " + "word " * 120)
            events = [ev async for ev in runtime.run_stream(req)]
            assert events[-1].type == EventType.RUN_FINISHED
        assert (await runtime.compact_session("ov")).compacted is True

    short_bg = _turns(6, words=40)
    cap = build_compaction_capability(speculative=True)
    worker = BackgroundCompaction(BackgroundOptions(), cap)
    worker.offer("bg-ov", resolved, short_bg)
    await asyncio.wait_for(worker._jobs["bg-ov"].task, timeout=3)
    assert worker.stats("bg-ov").state == "ready"
    assert len(bg_sessions) == 1
    next_req = _req([*short_bg, ModelRequest(parts=[UserPromptPart("next")])], resolved)
    adopted = worker.take("bg-ov", next_req)
    assert adopted is not None
    toks = estimate_message_tokens(short_bg)
    cut = max(i for i in range(len(short_bg)) if sum(toks[i:]) >= 100)
    assert adopted.messages[1:-1] == short_bg[cut:]
    await worker.close()


@pytest.mark.parametrize("capability_cls", [WindowedSummary, WindowedSliding])
async def test_portable_handlers_keep_whole_tool_pairs_and_single_oversized_pair(
    capability_cls: type[WindowedSummary | WindowedSliding],
) -> None:
    model = _model(8_000)
    handler: AbstractCapability[None] = capability_cls()
    history = [m for i in range(5) for m in _tool_turn(i, words=180, calls=2 if i == 4 else 1)]
    res = await handler.compact_history(_ctx(model), _req(history, model))
    assert res is not None
    assert {"c-4-0", "c-4-1"} <= _assert_balanced_tools(res.messages)

    oversized = [*_turns(2, words=40), *_tool_turn(9, words=4_500)]
    first = await handler.compact_history(_ctx(model), _req(oversized, model))
    assert first is not None
    _assert_balanced_tools(first.messages)
    assert await handler.compact_history(_ctx(model), _req(first.messages, model)) is None


async def test_reported_usage_and_instructions_exclusion() -> None:
    model = _model(8_000)
    handler = WindowedSliding()
    plain = _turns(12, words=120, prefix="q")
    reported: list[ModelMessage] = [
        ModelResponse(
            parts=m.parts, usage=RequestUsage(input_tokens=(i // 2 + 1) * 600, output_tokens=200)
        )
        if isinstance(m, ModelResponse)
        else m
        for i, m in enumerate(plain)
    ]
    r_plain = await handler.compact_history(_ctx(model), _req(plain, model))
    r_rep = await handler.compact_history(_ctx(model), _req(reported, model))
    assert r_plain is not None
    assert r_rep is not None
    assert len(r_rep.messages) < len(r_plain.messages)

    with_inst: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("q1")], instructions="rule " * 4_000),
        ModelResponse(parts=[TextPart("a1")]),
        ModelRequest(parts=[UserPromptPart("q2")], instructions="rule " * 4_000),
        ModelResponse(parts=[TextPart("a2")]),
    ]
    assert await WindowedSummary().compact_history(_ctx(model), _req(with_inst, model)) is None
    assert await WindowedSliding().compact_history(_ctx(model), _req(with_inst, model)) is None


async def test_focused_manual_short_history() -> None:
    seen: list[str] = []
    m200, strategy = _model(200_000, seen=seen), build_compaction_capability()

    one = _tool_turn(0, words=20)
    assert await compact_now(strategy, one, model=m200, focus="keep decisions") == one

    two = _turns(2, words=10)
    c_two = await compact_now(strategy, two, model=m200, focus="keep decisions")
    assert c_two[1:] == two[2:]
    assert "keep decisions" in seen[-1]

    fourteen = _turns(14, words=80)
    assert (await compact_now(strategy, fourteen, model=m200, focus="keep"))[1:] == fourteen[-2:]

    steered_one = _tool_turn(0, words=20, steer="mid steer", run_id="same")
    assert await compact_now(strategy, steered_one, model=m200, focus="keep") == steered_one

    steered_two = [*_turns(1, words=10), *_tool_turn(1, words=20, steer="mid steer", run_id="r2")]
    assert (await compact_now(strategy, steered_two, model=m200, focus="keep"))[1:] == steered_two[
        2:
    ]

    new_run: list[ModelMessage] = [
        ModelRequest(parts=[pin("pinned note")]),
        ModelRequest(parts=[UserPromptPart("first")], run_id="ra"),
        ModelResponse(
            parts=[ToolCallPart("run_code", {"code": "1"}, tool_call_id="ca")], run_id="ra"
        ),
        ModelRequest(
            parts=[ToolReturnPart("run_code", "ok", tool_call_id="ca"), UserPromptPart("second")],
            run_id="rb",
        ),
        ModelResponse(parts=[TextPart("second ans")], run_id="rb"),
    ]
    c_new = await compact_now(strategy, new_run, model=m200, focus="keep decisions")
    assert len(c_new) <= len(new_run)
    _assert_balanced_tools(c_new)

    assert await compact_now(strategy, two, model=m200, focus="   ") == two
    assert await compact_now(strategy, two, model=m200, focus=None) == two
    auto_req = _req(two, m200, reason="threshold", focus="keep")
    assert await WindowedSummary().compact_history(_ctx(m200), auto_req) is None

    m8 = _model(8_000, seen=seen)
    long_hist = _turns(12, words=120)
    c_long = await compact_now(strategy, long_hist, model=m8, focus="keep arch")
    assert "keep arch" in seen[-1]
    assert len(c_long[1:]) > 2
    assert sum(estimate_message_tokens(c_long[1:])) >= 800

    post_merged: list[ModelMessage] = [
        ModelRequest(parts=[CompactionPart(content="old"), UserPromptPart("a1")]),
        ModelResponse(parts=[TextPart("r1")]),
        ModelRequest(parts=[UserPromptPart("a2")]),
        ModelResponse(parts=[TextPart("r2")]),
    ]
    assert (await compact_now(strategy, post_merged, model=m200, focus="keep"))[1:] == post_merged[
        2:
    ]

    with pytest.raises(ModelAPIError):
        await compact_now(strategy, two, model=_model(200_000, fail=True), focus="keep")


async def test_previous_compaction_guard() -> None:
    model, summary, sliding = _model(8_000), WindowedSummary(), WindowedSliding()
    prior = ModelRequest(parts=[CompactionPart(content="prior")])
    cases: list[list[ModelMessage]] = [
        [prior, *_turns(2, words=20)],
        [prior, *_turns(2, words=20), ModelRequest(parts=[])],
        [
            ModelRequest(parts=[SystemPromptPart("sys " * 600), CompactionPart(content="prior")]),
            *_turns(1, words=20),
        ],
        [
            ModelRequest(parts=[CompactionPart(content="prior"), UserPromptPart("tiny")]),
            ModelResponse(parts=[TextPart("s")]),
            *_turns(1, words=1),
        ],
    ]
    for hist in cases:
        assert await summary.compact_history(_ctx(model), _req(hist, model)) is None
        assert await sliding.compact_history(_ctx(model), _req(hist, model)) is None

    sufficient = [ModelRequest(parts=[CompactionPart(content="prior")]), *_turns(8, words=140)]
    assert await summary.compact_history(_ctx(model), _req(sufficient, model)) is not None
    assert await sliding.compact_history(_ctx(model), _req(sufficient, model)) is not None

    merged_huge: list[ModelMessage] = [
        ModelRequest(parts=[CompactionPart(content="prior"), UserPromptPart("huge " * 1_200)]),
        ModelResponse(parts=[TextPart("ack")]),
        ModelRequest(parts=[UserPromptPart("follow")]),
        ModelResponse(parts=[TextPart("done")]),
    ]
    assert await summary.compact_history(_ctx(model), _req(merged_huge, model)) is not None

    overflow_hist: list[ModelMessage] = [
        *_turns(4, words=180, prefix="old"),
        ModelRequest(parts=[CompactionPart(content="prior"), UserPromptPart("tiny")]),
        ModelResponse(parts=[TextPart("s1")]),
        ModelRequest(parts=[UserPromptPart("next")]),
        ModelResponse(parts=[TextPart("s2")]),
    ]
    assert await summary.compact_history(_ctx(model), _req(overflow_hist, model)) is None
    assert await sliding.compact_history(_ctx(model), _req(overflow_hist, model)) is None
    ov_req = _req(overflow_hist, model, reason="context_overflow")
    assert await summary.compact_history(_ctx(model), ov_req) is not None
    assert await sliding.compact_history(_ctx(model), ov_req) is not None


async def test_summary_failure_falls_back_to_windowed_sliding_and_guards_mixed_opening() -> None:
    failing = _model(8_000, fail=True)
    history = _turns(10, words=140)
    fg = await Agent(
        failing, capabilities=[build_compaction_capability(InMemoryStepStore(), speculative=False)]
    ).compact_history(list(history), reason="threshold")
    assert fg.compactions[-1].handler == "sliding_window"
    spec = await Agent(
        failing, capabilities=[build_compaction_capability(speculative=True)]
    ).compact_history(list(history), reason="threshold")
    assert spec.compactions == []

    mixed: list[ModelMessage] = [
        ModelRequest(parts=[CompactionPart(content="prior")]),
        ModelResponse(
            parts=[ToolCallPart("run_code", {"code": "0"}, tool_call_id="c0")], run_id="r0"
        ),
        ModelRequest(
            parts=[
                ToolReturnPart("run_code", "orphan body", tool_call_id="c0"),
                UserPromptPart("OPENING_GUARD"),
            ],
            run_id="r0",
        ),
        ModelResponse(
            parts=[ToolCallPart("run_code", {"code": "1"}, tool_call_id="c1")], run_id="r0"
        ),
        ModelRequest(
            parts=[
                ToolReturnPart("run_code", "hidden output", tool_call_id="c1"),
                UserPromptPart("STEER_GUARD"),
            ],
            run_id="r0",
        ),
        ModelResponse(parts=[TextPart("after steer " * 120)], run_id="r0"),
        *_turns(8, words=140),
    ]
    res = await Agent(
        failing, capabilities=[build_compaction_capability(InMemoryStepStore(), speculative=False)]
    ).compact_history(list(mixed), reason="threshold")
    assert res.compactions[-1].handler == "sliding_window"
    compacted = res.all_messages()
    _assert_balanced_tools(compacted)
    assert not any(
        isinstance(p, ToolReturnPart) and p.tool_call_id in {"c0", "c1"}
        for m in compacted
        for p in m.parts
    )
    part = res.compactions[-1].part
    assert part.metadata is not None
    assert part.metadata["py_opening"] == "OPENING_GUARD"
    assert "STEER_GUARD" in part.metadata["py_steers"]
    assert isinstance(part.content, str)
    assert "OPENING_GUARD" in part.content
    assert "STEER_GUARD" in part.content
    assert "orphan body" not in part.content


@dataclass(frozen=True)
class _PolicyMetrics:
    kept_tokens: int
    fits: bool
    headroom: int
    steps: int
    pairs: int
    corrections: int


async def _measure_policy(
    messages: list[ModelMessage],
    *,
    window: int,
    strategy: AbstractCapability[None],
    step_words: int,
    markers: tuple[str, ...] = (),
) -> _PolicyMetrics:
    model = _model(window)
    result: CompactionResult | None = await strategy.compact_history(
        _ctx(model), _req(messages, model)
    )
    compacted = result.messages if result is not None else list(messages)
    if compacted and isinstance(compacted[0], ModelRequest):
        compacted = [
            ModelRequest(parts=compacted[0].parts, instructions=DEFAULT_SYSTEM_INSTRUCTIONS),
            *compacted[1:],
        ]
    used = estimate_context_tokens(compacted, model_request_parameters=_RUN_CODE_PARAMS)
    compact_limit, clear_limit = int(window * 0.85), int(window * 0.70)
    fits = used < compact_limit
    pairs = sum(
        1
        for m in compacted
        if isinstance(m, ModelResponse)
        for p in m.parts
        if isinstance(p, ToolCallPart)
    )
    user_text = "\n".join(
        str(p.content)
        for m in compacted
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, UserPromptPart)
    )
    clear: ClearToolResults[None] = ClearToolResults(
        keep_pairs=3, min_clear_tokens=2048, placeholder=COMPACTED_TOOL_PLACEHOLDER
    )
    sim, steps = list(compacted), 0
    while (
        steps < 120
        and estimate_context_tokens(sim, model_request_parameters=_RUN_CODE_PARAMS) < compact_limit
    ):
        steps += 1
        sim.extend(_tool_turn(10_000 + steps, words=step_words))
        if estimate_context_tokens(sim, model_request_parameters=_RUN_CODE_PARAMS) > clear_limit:
            cleared = await clear.compact_history(_ctx(model), _req(sim, model))
            if cleared is not None:
                sim = list(cleared.messages)
                if sim and isinstance(sim[0], ModelRequest):
                    sim[0] = ModelRequest(
                        parts=sim[0].parts, instructions=DEFAULT_SYSTEM_INSTRUCTIONS
                    )
    return _PolicyMetrics(
        kept_tokens=sum(estimate_message_tokens(compacted[1:])),
        fits=fits,
        headroom=compact_limit - used,
        steps=steps if fits else 0,
        pairs=pairs,
        corrections=sum(1 for marker in markers if marker in user_text),
    )


async def test_fixed_vs_windowed_comparison_metrics() -> None:
    fix = SummarizingCompaction(keep_messages=16)
    sl, win = SlidingWindowCompaction(keep_messages=8), WindowedSummary()
    d8 = [m for i in range(12) for m in _tool_turn(i, words=1_800)]
    f8 = await _measure_policy(d8, window=8_000, strategy=fix, step_words=350)
    fs8 = await _measure_policy(d8, window=8_000, strategy=sl, step_words=350)
    w8 = await _measure_policy(d8, window=8_000, strategy=win, step_words=350)
    assert not f8.fits
    assert not fs8.fits
    assert w8.fits
    assert w8.steps > 0

    d16 = [m for i in range(12) for m in _tool_turn(i, words=2_200)]
    f16 = await _measure_policy(d16, window=16_000, strategy=fix, step_words=500)
    w16 = await _measure_policy(d16, window=16_000, strategy=win, step_words=500)
    assert not f16.fits
    assert w16.fits
    assert w16.steps > 0

    sm = ("CORR_A", "CORR_B", "CORR_C")
    s16 = [
        m
        for i in range(24)
        for m in _tool_turn(i, words=40, steer=sm[i - 16] if 16 <= i < 19 else None)
    ]
    fs = await _measure_policy(s16, window=16_000, strategy=fix, step_words=40, markers=sm)
    ws = await _measure_policy(s16, window=16_000, strategy=win, step_words=40, markers=sm)
    assert ws.pairs > fs.pairs
    assert ws.corrections > fs.corrections

    mm = ("MID_CORR_1", "MID_CORR_2")
    m200 = [
        m
        for i in range(20)
        for m in _tool_turn(i, words=650, steer=mm[i - 15] if 15 <= i < 17 else None)
    ]
    s2k, s4k = SummarizingCompaction(keep_tokens=2_048), SummarizingCompaction(keep_tokens=4_096)
    c2 = await _measure_policy(m200, window=200_000, strategy=s2k, step_words=650, markers=mm)
    c4 = await _measure_policy(m200, window=200_000, strategy=s4k, step_words=650, markers=mm)
    c8 = await _measure_policy(m200, window=200_000, strategy=win, step_words=650, markers=mm)
    assert c8.corrections == 2
    assert c2.corrections < c8.corrections
    assert c8.pairs > c2.pairs
    assert c8.pairs >= c4.pairs
    assert c8.fits
    assert c8.headroom > 140_000

    d128 = [m for i in range(10) for m in _tool_turn(i, words=18_000)]
    f128 = await _measure_policy(d128, window=128_000, strategy=fix, step_words=4_000)
    w128 = await _measure_policy(d128, window=128_000, strategy=win, step_words=4_000)
    assert f128.steps == 0
    assert w128.fits
    assert w128.steps > 0

    d1m = [m for i in range(18) for m in _tool_turn(i, words=4_500)]
    u_pol = SummarizingCompaction(keep_tokens=100_000)
    u1m = await _measure_policy(d1m, window=1_000_000, strategy=u_pol, step_words=4_500)
    w1m = await _measure_policy(d1m, window=1_000_000, strategy=win, step_words=4_500)
    assert w1m.kept_tokens < u1m.kept_tokens // 4
    assert w1m.headroom > u1m.headroom
