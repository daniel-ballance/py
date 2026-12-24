"""Compaction changes serving history only. Transcript archives must unwind in order."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from ag_ui.core import ActivitySnapshotEvent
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
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.compaction import ClearToolResults, compact_now
from pydantic_ai_harness.step_persistence import InMemoryStepStore, StepStore
from textual.containers import VerticalScroll

from py_agent._shims.pydantic_ai_harness.code_mode_output import PlainCodeOutput, plain_code_output
from py_agent.config import PySettings
from py_agent.core.agent.context import SessionCompaction, build_compaction_capability
from py_agent.core.agent.native_history import archive_prefix, restore_transcript
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.transcript.widgets import SystemNoticeCard
from py_agent.plugins.session import SessionExtension


async def test_two_portable_summaries_restore_the_original_messages() -> None:
    store = InMemoryStepStore()
    strategy = build_compaction_capability(store)

    def summary(messages, info):
        return ModelResponse(parts=[TextPart("short summary")])

    model = FunctionModel(summary, profile=ModelProfile(context_window=8_000))
    history = []
    expected = []
    for n in range(2):
        for i in range(14):
            pair = [
                ModelRequest(parts=[UserPromptPart(f"{n}-{i}")]),
                ModelResponse(parts=[TextPart("long " * 100)]),
            ]
            history.extend(pair)
            expected.extend(pair)
        history = await compact_now(strategy, history, model=model)
        assert len(history) < len(expected)
        assert len(await store.list_runs()) == n + 1
        assert "0-0" in str(history[0])
        restored = await restore_transcript(store, history)
        assert [m.parts for m in restored] == [m.parts for m in expected]


@pytest.mark.parametrize(
    "metadata",
    [
        {"py_compaction_source": "py-context-missing"},
        {"py_compaction_source": "unrelated"},
        {"py_compaction_source": "py-context-missing", "py_replaced_parts": -1},
    ],
)
async def test_missing_archive_keeps_readable_tail(metadata: dict[str, object]) -> None:
    part = CompactionPart(content="summary", metadata=metadata)
    messages: list[ModelMessage] = [
        ModelRequest(parts=[part]),
        ModelRequest(parts=[UserPromptPart("tail")]),
    ]
    store = InMemoryStepStore()
    assert await restore_transcript(store, messages) == messages
    result = CompactionResult(messages=messages, part=part, handler="other", kept_from=None)
    await archive_prefix(store, messages, result)
    assert not await store.list_runs()


@pytest.mark.tui
async def test_compaction_notice_once_after_success(tmp_path: Path) -> None:
    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    app = PyApp(
        LocalRuntime(settings, model=FunctionModel(lambda *_: ModelResponse(parts=[]))), settings
    )
    async with app.run_test():
        transcript = app.query_one("#transcript", VerticalScroll)
        for status, count in [("started", 0), ("finished", 1), ("finished", 1)]:
            event = ActivitySnapshotEvent(
                message_id="m", activity_type="py.compaction", content={"status": status}
            )
            await app._stream.handle_event(transcript, event)
            notes = [str(w.render()) for w in app.query(SystemNoticeCard)]
            assert notes.count("Context compacted") == count


async def test_steering_survives_successive_summaries_without_tool_output() -> None:
    store = InMemoryStepStore()
    original: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("BLUEBIRD")], run_id="first"),
        ModelRequest(parts=[UserPromptPart("discarded")], run_id="first"),
        ModelRequest(parts=[UserPromptPart("recheck")], run_id="first"),
        ModelRequest(parts=[ToolReturnPart("run_code", "tool data"), UserPromptPart("CANARY")]),
        ModelRequest(
            parts=[UserPromptPart("go\n\n<referenced_file path=rules>large file")], run_id="first"
        ),
    ]
    history = original
    for _ in range(2):
        part = CompactionPart(content="short summary")
        compacted: list[ModelMessage] = [ModelRequest(parts=[part])]
        result = CompactionResult(messages=compacted, part=part, handler="summarizing", kept_from=1)
        await archive_prefix(store, history, result)
        history = compacted
        assert part.metadata is not None
        assert isinstance(part.content, str)
        assert part.metadata["py_steers"] == ["recheck", "CANARY", "go"]
        assert "BLUEBIRD" in part.content
        assert "CANARY" in part.content
        assert "tool data" not in part.content
        assert "large file" not in part.content
        assert await restore_transcript(store, history) == original


def _assert_complete_tool_pairs(messages: list[ModelMessage]) -> None:
    calls = [
        part.tool_call_id
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]
    returns = [
        part.tool_call_id
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert calls == returns


def _portable_model(handler: str) -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if handler == "sliding_window":
            raise ModelAPIError(model_name="test", message="summary unavailable")
        return ModelResponse(parts=[TextPart("short summary")])

    return FunctionModel(respond, profile=ModelProfile(context_window=8_000))


def _visible_opening_count(messages: list[ModelMessage], needle: str) -> int:
    count = 0
    for message in messages:
        for part in message.parts:
            if isinstance(part, CompactionPart) and isinstance(part.content, str):
                count += part.content.count(needle)
            elif isinstance(part, UserPromptPart) and needle in str(part.content):
                count += 1
    return count


@pytest.mark.parametrize(
    ("first_handler", "second_handler"),
    [
        ("summarizing", "summarizing"),
        ("summarizing", "sliding_window"),
        ("sliding_window", "summarizing"),
        ("sliding_window", "sliding_window"),
    ],
)
async def test_portable_chains_preserve_excerpts_tool_pairs_and_replay(
    first_handler: str, second_handler: str
) -> None:
    store = InMemoryStepStore()
    strategy = build_compaction_capability(store)
    round_one: list[ModelMessage] = [
        ModelRequest(
            parts=[UserPromptPart("BLUEBIRD\n\n<referenced_file path=rules>opening body")],
            run_id="r1",
        ),
        ModelResponse(
            parts=[ToolCallPart("run_code", {"code": "1"}, tool_call_id="c0")], run_id="r1"
        ),
        ModelRequest(
            parts=[
                ToolReturnPart("run_code", "secret tool output", tool_call_id="c0"),
                UserPromptPart("CANARY\n\n<referenced_file path=notes>steer body"),
            ],
            run_id="r1",
        ),
        ModelResponse(parts=[TextPart("ack " * 120)], run_id="r1"),
    ]
    for index in range(1, 8):
        call_id = f"c1-{index}"
        round_one.extend(
            [
                ModelRequest(parts=[UserPromptPart(f"step-1-{index}")], run_id=f"r1-{index}"),
                ModelResponse(
                    parts=[ToolCallPart("run_code", {"code": str(index)}, tool_call_id=call_id)],
                    run_id=f"r1-{index}",
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            "run_code", f"result {index} " + "data " * 80, tool_call_id=call_id
                        )
                    ],
                    run_id=f"r1-{index}",
                ),
                ModelResponse(parts=[TextPart(f"reply-1-{index}")], run_id=f"r1-{index}"),
            ]
        )

    expected = list(round_one)
    res1 = await Agent(_portable_model(first_handler), capabilities=[strategy]).compact_history(
        list(round_one), reason="threshold"
    )
    assert res1.compactions[-1].handler == first_handler
    history = res1.all_messages()
    part1 = res1.compactions[-1].part
    assert part1.metadata is not None
    assert part1.metadata["py_opening"] == "BLUEBIRD"
    assert part1.metadata["py_steers"] == ["CANARY"]
    assert _visible_opening_count(history, "BLUEBIRD") == 1
    assert isinstance(part1.content, str)
    assert "CANARY" in part1.content
    assert "secret tool output" not in part1.content
    assert "opening body" not in part1.content
    assert "steer body" not in part1.content
    _assert_complete_tool_pairs(history)
    assert [m.parts for m in await restore_transcript(store, history)] == [
        m.parts for m in expected
    ]

    round_two: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("round-2-start")], run_id="r2"),
        ModelResponse(
            parts=[ToolCallPart("run_code", {"code": "2"}, tool_call_id="c2-0")], run_id="r2"
        ),
        ModelRequest(
            parts=[
                ToolReturnPart("run_code", "second secret output", tool_call_id="c2-0"),
                UserPromptPart("SECOND_STEER\n\n<referenced_file path=more>more body"),
            ],
            run_id="r2",
        ),
        ModelResponse(parts=[TextPart("ack2 " * 120)], run_id="r2"),
    ]
    for index in range(1, 8):
        call_id = f"c2-{index}"
        round_two.extend(
            [
                ModelRequest(parts=[UserPromptPart(f"step-2-{index}")], run_id=f"r2-{index}"),
                ModelResponse(
                    parts=[ToolCallPart("run_code", {"code": str(index)}, tool_call_id=call_id)],
                    run_id=f"r2-{index}",
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            "run_code", f"result2 {index} " + "more " * 80, tool_call_id=call_id
                        )
                    ],
                    run_id=f"r2-{index}",
                ),
                ModelResponse(parts=[TextPart(f"reply-2-{index}")], run_id=f"r2-{index}"),
            ]
        )

    history.extend(round_two)
    expected.extend(round_two)
    res2 = await Agent(_portable_model(second_handler), capabilities=[strategy]).compact_history(
        list(history), reason="threshold"
    )
    assert res2.compactions[-1].handler == second_handler
    history2 = res2.all_messages()
    part2 = res2.compactions[-1].part
    assert part2.metadata is not None
    assert part2.metadata["py_opening"] == "BLUEBIRD"
    assert part2.metadata["py_steers"] == ["CANARY", "SECOND_STEER"]
    assert _visible_opening_count(history2, "BLUEBIRD") == 1
    assert isinstance(part2.content, str)
    assert "CANARY" in part2.content
    assert "SECOND_STEER" in part2.content
    assert "second secret output" not in part2.content
    assert "more body" not in part2.content
    _assert_complete_tool_pairs(history2)
    assert [m.parts for m in await restore_transcript(store, history2)] == [
        m.parts for m in expected
    ]


def _code_returns(messages: Sequence[ModelMessage]) -> list[object]:
    return [
        part.content
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == "run_code"
    ]


async def _archived_snapshots(store: StepStore) -> list[list[ModelMessage]]:
    return [
        snap.messages
        for run in await store.list_runs()
        if run.run_id.startswith("py-context-")
        and (snap := await store.latest_snapshot(run_id=run.run_id)) is not None
    ]


@pytest.mark.parametrize("handler", ["summarizing", "sliding_window"])
async def test_inline_portable_compaction_archives_original_run_code_envelopes(
    handler: str,
) -> None:
    store = InMemoryStepStore()
    summarizer_inputs: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        summarizer_inputs.append(list(messages))
        if handler == "sliding_window":
            raise ModelAPIError(model_name="test", message="summary unavailable")
        return ModelResponse(parts=[TextPart("short summary")])

    model = FunctionModel(respond, profile=ModelProfile(context_window=8_000))
    history: list[ModelMessage] = [
        msg
        for idx in range(1, 10)
        for msg in (
            ModelRequest(parts=[UserPromptPart(f"step-{idx}")], run_id=f"r-{idx}"),
            ModelResponse(
                parts=[
                    ToolCallPart("run_code", {"code": f"print({idx})"}, tool_call_id=f"c-{idx}")
                ],
                run_id=f"r-{idx}",
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        "run_code",
                        {"output": f"printed-{idx} " + "data " * 80},
                        tool_call_id=f"c-{idx}",
                    )
                ],
                run_id=f"r-{idx}",
            ),
            ModelResponse(parts=[TextPart(f"reply-{idx}")], run_id=f"r-{idx}"),
        )
    ]

    expected_returns = _code_returns(history)
    res = await Agent(
        model, capabilities=[PlainCodeOutput(), build_compaction_capability(store)]
    ).compact_history(list(history), reason="threshold")
    assert res.compactions[-1].handler == handler
    if handler == "summarizing":
        assert len(summarizer_inputs) == 1
        assert "printed-1" in str(summarizer_inputs[0])
        assert '{"output":' not in str(summarizer_inputs[0])
    archived = await _archived_snapshots(store)
    assert len(archived) == 1
    archived_returns = _code_returns(archived[0])
    assert archived_returns
    assert all(isinstance(item, dict) and set(item) == {"output"} for item in archived_returns)
    restored = await restore_transcript(store, res.all_messages())
    assert _code_returns(restored) == expected_returns
    assert [m.parts for m in restored] == [m.parts for m in history]


async def test_inline_clear_tool_results_archives_original_run_code_envelopes() -> None:
    store = InMemoryStepStore()
    clear = ClearToolResults(keep_pairs=1, min_clear_tokens=1, placeholder="[cleared]")
    wrapped = SessionCompaction(wrapped=clear, extensions=(), store=store)
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("u1")]),
        ModelResponse(parts=[ToolCallPart("run_code", {"code": "print(1)"}, tool_call_id="c1")]),
        ModelRequest(parts=[ToolReturnPart("run_code", {"output": "x" * 2000}, tool_call_id="c1")]),
        ModelResponse(parts=[ToolCallPart("run_code", {"code": "print(2)"}, tool_call_id="c2")]),
        ModelRequest(parts=[ToolReturnPart("run_code", {"output": "y" * 2000}, tool_call_id="c2")]),
        ModelResponse(parts=[TextPart("done")]),
    ]
    model = FunctionModel(
        lambda *_: ModelResponse(parts=[TextPart("ok")]),
        profile=ModelProfile(context_window=10_000),
    )
    res = await Agent(model, capabilities=[PlainCodeOutput(), wrapped]).compact_history(
        list(history), reason="threshold"
    )
    assert res.compactions[-1].handler == "clear_tool_results"
    archived = await _archived_snapshots(store)
    assert len(archived) == 1
    assert _code_returns(archived[0]) == [{"output": "x" * 2000}]
    restored = await restore_transcript(store, res.all_messages())
    assert _code_returns(restored) == [{"output": "x" * 2000}, {"output": "y" * 2000}]


class _FixedCompactor(AbstractCapability[None]):
    def __init__(self, kept: int) -> None:
        self.kept = kept

    async def compact_history(
        self, ctx: RunContext[None], request: CompactionRequest
    ) -> CompactionResult:
        _ = ctx
        part = CompactionPart(content="summary", kind="summary")
        tail = request.messages[len(request.messages) - self.kept :] if self.kept else []
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), *tail],
            kept_from=1,
            part=part,
            handler="summarizing",
        )


def _sample_persistent_history() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart("u0")]),
        ModelResponse(parts=[ToolCallPart("run_code", {"code": "print(1)"}, tool_call_id="c1")]),
        ModelRequest(parts=[ToolReturnPart("run_code", {"output": "1\n"}, tool_call_id="c1")]),
        ModelResponse(parts=[TextPart("r1")]),
        ModelRequest(parts=[UserPromptPart("u2")]),
    ]


async def _compact_and_archive(
    ctx_messages: list[ModelMessage],
    req_messages: list[ModelMessage],
    *,
    kept: int = 1,
    extensions: tuple[SessionExtension, ...] = (),
) -> tuple[InMemoryStepStore, CompactionResult, list[ModelMessage]]:
    model = FunctionModel(lambda *_: ModelResponse(parts=[TextPart("ok")]))
    store = InMemoryStepStore()
    cap = SessionCompaction(wrapped=_FixedCompactor(kept), extensions=extensions, store=store)
    ctx = RunContext(
        deps=None, model=model, usage=RunUsage(), messages=ctx_messages, conversation_id="chat"
    )
    req = CompactionRequest(
        reason="threshold",
        messages=req_messages,
        conversation_request=CompactionModelRequest(
            model=model, settings=None, parameters=ModelRequestParameters()
        ),
    )
    result = await cap.compact_history(ctx, req)
    assert result is not None
    return store, result, (await _archived_snapshots(store))[0]


async def test_session_compaction_alignment_fallbacks() -> None:
    persistent = _sample_persistent_history()
    u0, tc1, _tr1, _r1, u2 = persistent
    rewritten = [plain_code_output(m) for m in persistent]
    _, _, snap_empty = await _compact_and_archive([], rewritten)
    assert _code_returns(snap_empty) == ["1\n"]
    inserted = ModelRequest(parts=[UserPromptPart("inserted")])
    _, _, snap_ins = await _compact_and_archive([u0, tc1], [u0, tc1, inserted, u2])
    assert snap_ins == [u0, tc1, inserted]
    _, _, snap_none = await _compact_and_archive(persistent, rewritten, kept=len(rewritten))
    assert snap_none == []
    steered = ModelRequest(
        parts=[
            ToolReturnPart("run_code", {"output": "2\n"}, tool_call_id="c2"),
            UserPromptPart("s"),
        ]
    )
    steered_history = [u0, tc1, steered, u2]
    _, _, snap_steered = await _compact_and_archive(
        steered_history, [plain_code_output(m) for m in steered_history]
    )
    assert snap_steered == steered_history[:3]
    assert _code_returns(snap_steered) == [{"output": "2\n"}]


def _redact_part(part: ModelRequestPart) -> ModelRequestPart:
    if isinstance(part, UserPromptPart) and isinstance(part.content, str):
        return replace(part, content=part.content.replace("SECRET-123", "[redacted]"))
    return part


async def test_summarizing_compaction_excerpts_respect_request_redaction() -> None:
    class _Redact(AbstractCapability[None]):
        async def before_model_request(
            self, ctx: RunContext[None], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            _ = ctx
            msgs: list[ModelMessage] = [
                replace(m, parts=[_redact_part(p) for p in m.parts])
                if isinstance(m, ModelRequest)
                else m
                for m in request_context.messages
            ]
            return replace(request_context, messages=msgs)

    store = InMemoryStepStore()
    model = FunctionModel(
        lambda *_: ModelResponse(parts=[TextPart("short summary")]),
        profile=ModelProfile(context_window=8_000),
    )
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("my key is SECRET-123 keep it")], run_id="r0"),
        ModelResponse(parts=[ToolCallPart("run_code", {"code": "print(1)"}, tool_call_id="c0")]),
        ModelRequest(
            parts=[ToolReturnPart("run_code", {"output": "out " + "x " * 120}, tool_call_id="c0")]
        ),
        ModelResponse(parts=[TextPart("ack " * 120)]),
    ]
    for idx in range(1, 8):
        history.append(ModelRequest(parts=[UserPromptPart(f"turn-{idx}")], run_id=f"r{idx}"))
        history.append(ModelResponse(parts=[TextPart("body " * 120)], run_id=f"r{idx}"))
    res = await Agent(
        model, capabilities=[_Redact(), PlainCodeOutput(), build_compaction_capability(store)]
    ).compact_history(list(history), reason="threshold")
    part = res.compactions[-1].part
    assert isinstance(part.content, str)
    assert "[redacted]" in part.content
    assert "SECRET-123" not in part.content
    assert part.metadata is not None
    assert part.metadata["py_opening"] == "my key is [redacted] keep it"
    restored = await restore_transcript(store, res.all_messages())
    assert _code_returns(restored) == [{"output": "out " + "x " * 120}]
    assert [m.parts for m in restored] == [m.parts for m in history]


async def test_session_compaction_alignment_extensions_and_view_edits() -> None:
    persistent = _sample_persistent_history()
    u0, tc1, _tr1, _r1, u2 = persistent
    rewritten = [plain_code_output(m) for m in persistent]

    class _InsertReminder(SessionExtension):
        async def after_compaction(
            self, thread: str, messages: list[ModelMessage], kept_from: int
        ) -> int:
            _ = thread
            messages.insert(kept_from, ModelRequest(parts=[UserPromptPart("plan reminder")]))
            return kept_from + 1

    store_ext, res_ext, snap_ext = await _compact_and_archive(
        persistent, rewritten, extensions=(_InsertReminder(),)
    )
    assert res_ext.kept_from == 2
    assert snap_ext == persistent[:4]
    assert await restore_transcript(store_ext, res_ext.messages) == persistent

    store_rem = InMemoryStepStore()
    part_rem = CompactionPart(content="sum", kind="summary")
    res_rem = CompactionResult(
        messages=[ModelRequest(parts=[part_rem]), u2],
        kept_from=1,
        part=part_rem,
        handler="summarizing",
    )
    await archive_prefix(store_rem, [u0, tc1, rewritten[2], u2], res_rem, persistent=persistent)
    assert (await _archived_snapshots(store_rem))[0] == persistent[:4]
    assert await restore_transcript(store_rem, [ModelRequest(parts=[part_rem]), u2]) == persistent

    class _ReplaceTwo(AbstractCapability[None]):
        async def prepare_model_request(
            self, ctx: RunContext[None], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            _ = ctx
            msgs = list(request_context.messages)
            msgs[1] = ModelResponse(parts=[TextPart("sub-1")])
            msgs[2] = ModelRequest(parts=[UserPromptPart("sub-2")])
            return replace(request_context, messages=msgs)

    store_sub = InMemoryStepStore()
    sub_msgs: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("p0")]),
        ModelResponse(parts=[TextPart("p1")]),
        ModelRequest(parts=[UserPromptPart("p2")]),
        ModelResponse(parts=[TextPart("p3")]),
        ModelRequest(parts=[UserPromptPart("p4")]),
    ]
    model = FunctionModel(lambda *_: ModelResponse(parts=[TextPart("ok")]))
    sub_res = await Agent(
        model,
        capabilities=[
            _ReplaceTwo(),
            SessionCompaction(wrapped=_FixedCompactor(3), extensions=(), store=store_sub),
        ],
    ).compact_history(list(sub_msgs), reason="threshold")
    assert [m.parts for m in await restore_transcript(store_sub, sub_res.all_messages())] == [
        m.parts for m in sub_msgs
    ]
