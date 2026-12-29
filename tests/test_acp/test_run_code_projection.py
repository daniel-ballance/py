"""ACP projection and live/replay parity for parent run_code calls alongside child rows."""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import cast

import pytest
from acp import schema as v1
from acp.agent import AgentSideConnection
from acp.experimental.v2 import schema as acp
from ag_ui.core import (
    ActivitySnapshotEvent,
    AssistantMessage,
    FunctionCall,
    MessagesSnapshotEvent,
    ToolCall,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
    ToolMessage,
)
from ag_ui.core import TextPart as AguiTextPart
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.acp.code_mode import run_code_result
from py_agent.interfaces.acp.events import Projection, tool
from py_agent.interfaces.acp.v1 import LegacyClient
from py_agent.plugins.recall_view import HISTORY
from py_agent.plugins.tool_activity import CODE_GROUP, CodeCall, CodeGroup, output_digest
from py_agent.plugins.tool_io import finished as live_finished
from py_agent.protocol import ACTIVITY_CODE_MODE_TOOL, ACTIVITY_CODE_MODE_TOOL_IO, RunRequest


def _tool_updates(updates: list[object]) -> list[acp.SessionToolCallUpdate]:
    return [u for u in updates if isinstance(u, acp.SessionToolCallUpdate)]


def _text(update: acp.SessionToolCallUpdate) -> str:
    assert update.content is not None
    assert len(update.content) == 1
    block = update.content[0].content
    assert isinstance(block, acp.TextContentBlock)
    return block.text


def _legacy(capture: object) -> LegacyClient:
    return LegacyClient(cast("AgentSideConnection", capture))


class _V1Capture:
    def __init__(self) -> None:
        self.updates: list[v1.ToolCallStart | v1.ToolCallProgress] = []

    async def session_update(
        self, session_id: str, update: v1.ToolCallStart | v1.ToolCallProgress
    ) -> None:
        assert session_id == "s"
        self.updates.append(update)


async def _run_script(
    tmp_path: Path, code: str, *, thread_id: str = "t"
) -> tuple[list[acp.SessionToolCallUpdate], list[acp.SessionToolCallUpdate]]:
    async def stream(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
        else:
            yield "Done."

    settings = PySettings(workspace=tmp_path, no_plugins=True)
    async with LocalRuntime(settings, model=FunctionModel(stream_function=stream)) as runtime:
        events = [e async for e in runtime.run_stream(RunRequest(thread_id=thread_id, prompt="go"))]
        snapshot = await runtime.load_messages_snapshot(thread_id)
    live_view = Projection(tmp_path)
    live = _tool_updates([u for e in events for u in live_view.event(e)])
    replayed = _tool_updates(list(Projection(tmp_path).replay(snapshot)))
    return live, replayed


@pytest.mark.parametrize(
    ("args", "expected_title"),
    [
        ({"code": "x = 1\ny = 2"}, "run_code x = 1"),
        (
            {"code": "\n  \n  await read_file(path='a.py')\n"},
            "run_code await read_file(path='a.py')",
        ),
        ({"code": "   \n  "}, "run_code"),
        ({}, "run_code"),
        ("invalid-json", "run_code"),
        ({"code": "a" * 200}, f"run_code {'a' * 160}"),
    ],
)
def test_run_code_titles_and_non_execute_kind(
    tmp_path: Path, args: object, expected_title: str
) -> None:
    update = tool("run_code", "rc1", args, tmp_path)
    assert update.kind == "other"
    assert update.title == expected_title
    assert update.locations == []


@pytest.mark.integration
async def test_run_code_unwraps_printed_and_returned_output_with_replay_parity(
    tmp_path: Path,
) -> None:
    live, replayed = await _run_script(tmp_path, '\n\nprint("step 1")\nprint("   indented")\n42')
    assert len(live) == 3
    pending, running, done = live
    assert (pending.kind, pending.status, pending.title) == ("other", "pending", "run_code")
    assert (running.kind, running.status) == ("other", "in_progress")
    assert running.title == 'run_code print("step 1")'
    assert done.status == "completed"
    assert done.raw_output == "step 1\n   indented\n42"
    assert _text(done) == "step 1\n   indented\n42"
    assert '{"output"' not in str(done)
    assert replayed == [running, done]

    capture = _V1Capture()
    legacy = _legacy(capture)
    for update in live:
        await legacy.session_update("s", update)
    assert capture.updates[0].kind == "other"
    assert capture.updates[1].title == 'run_code print("step 1")'


@pytest.mark.integration
async def test_run_code_live_child_dedupe_and_replay_preserves_visible_output(
    tmp_path: Path,
) -> None:
    (tmp_path / "note.txt").write_text("alpha\nbeta\n", encoding="utf-8")

    # 1) Live deduplicates echoed read_file because child row shows it; replay keeps unwrapped text.
    echo_live, echo_replay = await _run_script(
        tmp_path, 'text = await read_file(path="note.txt")\nprint(text)', thread_id="t-echo"
    )
    parent_live = [u for u in echo_live if "__" not in u.tool_call_id]
    child_live = [u for u in echo_live if "__" in u.tool_call_id]
    assert len(child_live) == 2
    assert child_live[0].kind == "read"
    assert "alpha" in str(child_live[1].raw_output)
    assert parent_live[1].kind == "other"
    assert parent_live[1].title == 'run_code text = await read_file(path="note.txt")'
    assert (parent_live[2].status, parent_live[2].raw_output, parent_live[2].content) == (
        "completed",
        None,
        None,
    )
    assert len(echo_replay) == 2
    assert echo_replay[0] == parent_live[1]
    assert echo_replay[1].status == "completed"
    assert "alpha" in _text(echo_replay[1])
    assert '{"output"' not in _text(echo_replay[1])

    # 2) Child echo + distinct summary: the script's own output is kept whole, live and on replay.
    mixed_live, mixed_replay = await _run_script(
        tmp_path,
        'text = await read_file(path="note.txt")\nprint(text)\nprint("summary: ok")',
        thread_id="t-mixed",
    )
    mixed_parent = [u for u in mixed_live if "__" not in u.tool_call_id]
    assert "alpha" in _text(mixed_parent[2])
    assert "summary: ok" in _text(mixed_parent[2])
    assert mixed_replay == mixed_parent[1:]
    assert '{"output"' not in _text(mixed_replay[1])

    # 3) Script returning None (CodeMode returns "{}"): no "{}" or blank block live or on replay.
    none_live, none_replay = await _run_script(
        tmp_path, 'await write_file(path="out.txt", content="hi")\nNone', thread_id="t-none"
    )
    none_parent = [u for u in none_live if "__" not in u.tool_call_id]
    assert (none_parent[2].status, none_parent[2].raw_output, none_parent[2].content) == (
        "completed",
        None,
        None,
    )
    assert none_replay == none_parent[1:]

    # 4) Runtime failure: failed status and traceback match live and replay.
    fail_live, fail_replay = await _run_script(tmp_path, "1 / 0", thread_id="t-fail")
    assert fail_live[2].status == "failed"
    assert "ZeroDivisionError" in _text(fail_live[2])
    assert fail_replay == fail_live[1:]


@pytest.mark.integration
async def test_run_code_large_printed_file_deduplicates_on_live_and_preserves_on_replay(
    tmp_path: Path,
) -> None:
    large = "0123456789abcdef\n" * 800
    (tmp_path / "big.txt").write_text(large, encoding="utf-8")
    live, replayed = await _run_script(
        tmp_path, 'text = await read_file(path="big.txt")\nprint(text)', thread_id="t-big"
    )
    parent_live = [u for u in live if "__" not in u.tool_call_id]
    assert (parent_live[2].status, parent_live[2].raw_output, parent_live[2].content) == (
        "completed",
        None,
        None,
    )
    assert replayed[1].status == "completed"
    assert "0123456789abcdef" in _text(replayed[1])
    assert '{"output"' not in _text(replayed[1])


@pytest.mark.integration
async def test_run_code_arbitrary_dicts_never_trigger_false_failure_or_unwrap(
    tmp_path: Path,
) -> None:
    cases: tuple[tuple[str, dict[str, object]], ...] = (
        ('{"error": "no matching rows"}', {"error": "no matching rows"}),
        ('{"error": 3, "result": 10}', {"error": 3, "result": 10}),
        ('{"result": None}', {"result": None}),
        ('{"output": ""}', {"output": ""}),
        ('{"output": "", "result": 42}', {"output": "", "result": 42}),
        ('{"output": "x", "result": None}', {"output": "x", "result": None}),
    )
    for idx, (expr, expected) in enumerate(cases):
        live, replayed = await _run_script(tmp_path, expr, thread_id=f"t-dict-{idx}")
        assert live[2].status == "completed"
        assert replayed == live[1:]
        assert json.loads(_text(live[2])) == expected


def _project_pair(
    tmp_path: Path,
    content: str | list[AguiTextPart],
    *,
    calls: list[CodeCall] | None = None,
    emit_live_children: bool = False,
) -> tuple[list[acp.SessionToolCallUpdate], list[acp.SessionToolCallUpdate]]:
    rows = calls or []
    meta = {CODE_GROUP: CodeGroup(calls=rows, elapsed=0.1).model_dump()}
    live_view = Projection(tmp_path)
    live_items: list[object] = []
    live_items.extend(
        live_view.event(ToolCallStartEvent(tool_call_id="c1", tool_call_name="run_code"))
    )
    live_items.extend(
        live_view.event(ToolCallArgsEvent(tool_call_id="c1", delta='{"code":"x = 1"}'))
    )
    live_items.extend(live_view.event(ToolCallEndEvent(tool_call_id="c1")))
    if emit_live_children:
        for row in rows:
            if row.tool_name != HISTORY:
                io = live_finished(row.tool_name, row.card_output).model_dump(
                    mode="json", exclude_defaults=True
                )
                live_items.extend(
                    live_view.event(
                        ActivitySnapshotEvent(
                            message_id="io",
                            activity_type=ACTIVITY_CODE_MODE_TOOL_IO,
                            content={"toolCallId": row.tool_call_id, "status": "finished", **io},
                        )
                    )
                )
            live_items.extend(
                live_view.event(
                    ActivitySnapshotEvent(
                        message_id="row",
                        activity_type=ACTIVITY_CODE_MODE_TOOL,
                        content={**row.model_dump(exclude_defaults=True), "status": "finished"},
                    )
                )
            )
    live_items.extend(
        live_view.event(
            ToolCallResultEvent(message_id="m", tool_call_id="c1", content=content, metadata=meta)
        )
    )
    snapshot = MessagesSnapshotEvent(
        messages=[
            AssistantMessage(
                id="a",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        function=FunctionCall(name="run_code", arguments='{"code":"x = 1"}'),
                    )
                ],
            ),
            ToolMessage(id="m", tool_call_id="c1", content=content, metadata=meta),
        ]
    )
    return _tool_updates(live_items), _tool_updates(list(Projection(tmp_path).replay(snapshot)))


def test_run_code_envelope_variants_and_multimodal_parity(tmp_path: Path) -> None:
    live, replay = _project_pair(tmp_path, '{"output":"ok\\n","result":0}')
    assert _text(live[-1]) == "ok\n0"
    assert live[1:] == replay

    live, replay = _project_pair(tmp_path, '{"output":"ok\\n","result":false}')
    assert _text(live[-1]) == "ok\nfalse"
    assert live[1:] == replay

    live, replay = _project_pair(tmp_path, '{"output":"ok\\n","result":{"error":"x"}}')
    assert live[-1].status == "completed"
    assert _text(live[-1]) == 'ok\n{\n  "error": "x"\n}'
    assert live[1:] == replay

    live, replay = _project_pair(tmp_path, [AguiTextPart(text='{"output":"from parts\\n"}')])
    assert _text(live[-1]) == "from parts"
    assert live[1:] == replay

    live, replay = _project_pair(tmp_path, '{"custom": 1}')
    assert _text(live[-1]) == '{"custom": 1}'
    assert live[1:] == replay

    live, replay = _project_pair(tmp_path, "{not valid json")
    assert _text(live[-1]) == "{not valid json"
    assert live[1:] == replay


def _child(output: str, *, whole: str = "", key: str = "c1__1") -> CodeCall:
    return CodeCall(
        tool_call_id=key,
        tool_name="shell",
        summary="shell(run)",
        card_output=output,
        clipped_digest=output_digest(whole) if whole else "",
        status="finished",
    )


@pytest.mark.parametrize(
    ("content", "child"),
    [
        (json.dumps({"output": "1\n\n"}), _child("1\n")),
        (json.dumps({"output": "1\n"}), _child("1\n")),
        ("1\n", _child("1\n")),
        (json.dumps({"output": "a\nb\nc\n"}), _child("a\n… later output omitted", whole="a\nb\nc")),
    ],
)
def test_run_code_hides_output_only_when_one_child_shows_all_of_it(
    tmp_path: Path, content: str, child: CodeCall
) -> None:
    live, replay = _project_pair(tmp_path, content, calls=[child], emit_live_children=True)
    assert (live[-1].status, live[-1].raw_output, live[-1].content) == ("completed", None, None)
    assert _text(replay[-1])


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('{"tests": "ok", "seconds": 12}', '{"tests": "ok", "seconds": 12}'),
        ('{"passed": "ok"}', '{"passed": "ok"}'),
        ('["ok", "ok", "bad"]', '["ok", "ok", "bad"]'),
        ('{"output": "ok\\n", "result": "ok"}', "ok\nok"),
        ('{"output": "count:\\nok\\n2\\n"}', "count:\nok\n2"),
        ('{"output": "x", "result": {"lint": "ok"}}', 'x\n{\n  "lint": "ok"\n}'),
    ],
)
def test_run_code_never_edits_results_that_resemble_a_child(
    tmp_path: Path, content: str, expected: str
) -> None:
    calls = [_child("ok"), _child("bad", key="c1__2")]
    live, replay = _project_pair(tmp_path, content, calls=calls, emit_live_children=True)
    assert _text(live[-1]) == expected
    assert _text(replay[-1]) == expected


def test_run_code_failure_is_shown_even_when_a_child_shows_the_same_text() -> None:
    done = run_code_result("c1", "boom", [_child("boom")], failed=True)
    assert (done.status, _text(done)) == ("failed", "boom")


@pytest.mark.timeout(10)
@pytest.mark.parametrize("card", ["{}\n… later output omitted", "… earlier output omitted\n{}"])
def test_run_code_repetitive_clipped_output_does_not_stall(card: str) -> None:
    text = "x\n" * 50_000
    child = _child(card.format("x\n" * 1_000), whole="something else")
    done = run_code_result("c1", json.dumps({"output": text}), [child])
    assert _text(done) == text.rstrip()


def test_run_code_recall_echoes_strip_live_and_on_replay(tmp_path: Path) -> None:
    recall_raw = "Found 1 match(es)\n\n[run: r1]\n[0] User: OSPREY"
    recall_row = CodeCall(
        tool_call_id="c1__1",
        tool_name=HISTORY,
        summary='recall "osprey" · 1 match',
        card_output="User: OSPREY",
        status="finished",
        clipped_digest=output_digest(recall_raw),
        echo_chars=len(recall_raw),
    )
    live, replay = _project_pair(
        tmp_path,
        json.dumps({"output": f"{recall_raw}\n", "result": "my answer"}),
        calls=[recall_row],
        emit_live_children=True,
    )
    assert _text(live[-1]) == "my answer"
    assert [u.tool_call_id for u in replay] == ["c1", "c1__1", "c1"]
    assert (replay[1].kind, replay[1].title) == ("search", 'recall "osprey" · 1 match')
    assert _text(replay[-1]) == "my answer"
