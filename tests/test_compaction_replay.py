"""Compaction changes serving history only. Transcript archives must unwind in order."""

from pathlib import Path

import pytest
from ag_ui.core import ActivitySnapshotEvent
from pydantic_ai import Agent, ModelAPIError
from pydantic_ai.capabilities import CompactionResult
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
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai_harness.compaction import compact_now
from pydantic_ai_harness.step_persistence import InMemoryStepStore
from textual.containers import VerticalScroll

from py_agent.config import PySettings
from py_agent.core.agent.context import build_compaction_capability
from py_agent.core.agent.native_history import archive_prefix, restore_transcript
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.transcript.widgets import SystemNoticeCard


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
