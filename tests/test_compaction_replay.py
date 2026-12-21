"""Compaction changes serving history only. Transcript archives must unwind in order."""

from pathlib import Path

import pytest
from ag_ui.core import ActivitySnapshotEvent
from pydantic_ai.capabilities import CompactionResult
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel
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

    model = FunctionModel(summary)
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
