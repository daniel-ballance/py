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

    # 2) Child echo + distinct summary: live keeps only summary; replay unwraps both cleanly.
    mixed_live, mixed_replay = await _run_script(
        tmp_path,
        'text = await read_file(path="note.txt")\nprint(text)\nprint("summary: ok")',
        thread_id="t-mixed",
    )
    mixed_parent = [u for u in mixed_live if "__" not in u.tool_call_id]
    assert mixed_parent[2].raw_output == "summary: ok"
    assert _text(mixed_parent[2]) == "summary: ok"
    assert mixed_replay[0] == mixed_parent[1]
    assert "alpha" in _text(mixed_replay[1])
    assert "summary: ok" in _text(mixed_replay[1])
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

    # Large clipped file printed alongside a summary: live keeps only summary, replay keeps both.
    mixed_live, mixed_replay = await _run_script(
        tmp_path,
        'text = await read_file(path="big.txt")\nprint(text)\nprint("summary: ok")',
        thread_id="t-big-summary",
    )
    mixed_parent = [u for u in mixed_live if "__" not in u.tool_call_id]
    assert mixed_parent[2].status == "completed"
    assert mixed_parent[2].raw_output == "summary: ok"
    assert _text(mixed_parent[2]) == "summary: ok"
    assert mixed_replay[1].status == "completed"
    assert "0123456789abcdef" in _text(mixed_replay[1])
    assert "summary: ok" in _text(mixed_replay[1])
    assert '{"output"' not in _text(mixed_replay[1])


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


def test_run_code_live_child_echoes_short_lines_and_recall_parity(tmp_path: Path) -> None:
    # Short child result ("1\n") does NOT corrupt unrelated lines like "count:\n1\n2\n",
    # but still deduplicates when the entire printed output is that child echo.
    short_child = [
        CodeCall(
            tool_call_id="c1__1",
            tool_name="shell",
            summary="shell(echo 1)",
            card_output="1\n",
            status="finished",
        )
    ]
    live, replay = _project_pair(
        tmp_path, '{"output":"count:\\n1\\n2\\n"}', calls=short_child, emit_live_children=True
    )
    assert _text(live[-1]) == "count:\n1\n2"
    assert _text(replay[-1]) == "count:\n1\n2"

    live, _ = _project_pair(
        tmp_path, '{"output":"1\\n\\n"}', calls=short_child, emit_live_children=True
    )
    assert (live[-1].raw_output, live[-1].content) == (None, None)

    long_file = "[a.txt | 2 lines | hash:abc123]\n     1\tline one\n     2\tline two\n"
    clipped_text = ("x" * 12_020) + "\n"
    child_calls = [
        CodeCall(
            tool_call_id="c1__1",
            tool_name="read_file",
            summary="read_file(a.txt)",
            card_output=long_file,
            status="finished",
        ),
        CodeCall(
            tool_call_id="c1__2",
            tool_name="shell",
            summary="shell(big)",
            card_output="x" * 100 + "\n… later output omitted",
            clipped_digest=output_digest(clipped_text),
            status="finished",
        ),
    ]
    # Live with emitted children strips clipped newline-terminated print + container echoes.
    live, _ = _project_pair(
        tmp_path,
        json.dumps({"output": f"{clipped_text}\n", "result": [clipped_text]}),
        calls=child_calls,
        emit_live_children=True,
    )
    assert (live[-1].raw_output, live[-1].content) == (None, None)

    # Multi-line sub-block followed by clipped output removes both cleanly.
    live, _ = _project_pair(
        tmp_path,
        json.dumps({"output": f"{long_file}\n{clipped_text}"}),
        calls=child_calls,
        emit_live_children=True,
    )
    assert (live[-1].raw_output, live[-1].content) == (None, None)

    # Short child echo followed by multi-line sub-block: sub-block strips first, then
    # the remaining exact short child echo is also removed.
    live, _ = _project_pair(
        tmp_path,
        json.dumps({"output": f"1\n{long_file}\n"}),
        calls=[child_calls[0], short_child[0].model_copy(update={"tool_call_id": "c1__2"})],
        emit_live_children=True,
    )
    assert (live[-1].raw_output, live[-1].content) == (None, None)

    # Single-newline boundary (elif branch) + scalar result echo stripped; distinct print kept.
    live, _ = _project_pair(
        tmp_path,
        json.dumps({"output": f"before\n{long_file}after\n", "result": long_file}),
        calls=child_calls,
        emit_live_children=True,
    )
    assert _text(live[-1]) == "before\nafter"

    # Container echoes in envelope and direct list/dict/string results.
    live, _ = _project_pair(
        tmp_path,
        json.dumps({"output": f"before\n{long_file}\nafter\n", "result": [long_file, "kept", ""]}),
        calls=child_calls,
        emit_live_children=True,
    )
    assert _text(live[-1]) == 'before\nafter\n[\n  "kept",\n  ""\n]'

    raw_nested = json.dumps({"result": {"echo": clipped_text, "note": "kept"}})
    live, _ = _project_pair(tmp_path, raw_nested, calls=child_calls, emit_live_children=True)
    assert _text(live[-1]) == raw_nested

    live, _ = _project_pair(
        tmp_path,
        json.dumps({"output": "ok\n", "result": {"echo": clipped_text, "note": "kept"}}),
        calls=child_calls,
        emit_live_children=True,
    )
    assert _text(live[-1]) == 'ok\n{\n  "note": "kept"\n}'

    live, _ = _project_pair(
        tmp_path, json.dumps([clipped_text, "direct"]), calls=child_calls, emit_live_children=True
    )
    assert _text(live[-1]) == '[\n  "direct"\n]'

    live, _ = _project_pair(
        tmp_path, json.dumps([clipped_text]), calls=child_calls, emit_live_children=True
    )
    assert (live[-1].raw_output, live[-1].content) == (None, None)

    live, _ = _project_pair(tmp_path, clipped_text, calls=child_calls, emit_live_children=True)
    assert (live[-1].raw_output, live[-1].content) == (None, None)

    # Recall echoes strip in BOTH live and replay, and remaining envelope fields unwrap cleanly.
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


def test_run_code_clipped_head_and_tail_subblock_stripping(tmp_path: Path) -> None:
    # Head-clipped output without trailing newline: mid-line decoy, followed by summary, and at EOF.
    head_body = "head-line-1\nhead-line-2\nhead-tail-end"
    head_prefix = "head-line-1\nhead"
    head_row = [
        CodeCall(
            tool_call_id="c1__1",
            tool_name="read_file",
            summary="read_file(h.txt)",
            card_output=f"{head_prefix}\n… later output omitted",
            clipped_digest=output_digest(head_body),
            status="finished",
        )
    ]
    live, replay = _project_pair(
        tmp_path,
        json.dumps({"output": f"note:{head_prefix}\n{head_body}\nsummary: ok\n"}),
        calls=head_row,
        emit_live_children=True,
    )
    assert _text(live[-1]) == f"note:{head_prefix}\nsummary: ok"
    assert head_body in _text(replay[-1])

    live, _ = _project_pair(
        tmp_path,
        json.dumps({"output": f"header\n{head_body}"}),
        calls=head_row,
        emit_live_children=True,
    )
    assert _text(live[-1]) == "header"

    live, _ = _project_pair(
        tmp_path,
        json.dumps({"output": f"{head_prefix}\ndifferent-tail\n"}),
        calls=head_row,
        emit_live_children=True,
    )
    assert _text(live[-1]) == f"{head_prefix}\ndifferent-tail"

    # Tail-clipped shell output: mid-line suffix decoy, real match with leading/trailing lines,
    # and digest mismatch leaving text intact.
    shell_body = "early-line\nshell-mid\nshell-final"
    shell_suffix = "shell-mid\nshell-final"
    tail_row = [
        CodeCall(
            tool_call_id="c1__1",
            tool_name="shell",
            summary="shell(run)",
            card_output=f"… earlier output omitted\n{shell_suffix}",
            clipped_digest=output_digest(shell_body),
            status="finished",
        )
    ]
    live, replay = _project_pair(
        tmp_path,
        json.dumps({"output": f"prefix\n{shell_suffix}extra\n{shell_body}\ndone\n"}),
        calls=tail_row,
        emit_live_children=True,
    )
    assert _text(live[-1]) == f"prefix\n{shell_suffix}extra\ndone"
    assert shell_body in _text(replay[-1])

    live, _ = _project_pair(
        tmp_path,
        json.dumps({"output": f"other-start\n{shell_suffix}\nkeep\n"}),
        calls=tail_row,
        emit_live_children=True,
    )
    assert _text(live[-1]) == f"other-start\n{shell_suffix}\nkeep"

    # Budget-exhausted clipped row without head/tail marker leaves text intact.
    limit_row = [
        CodeCall(
            tool_call_id="c1__1",
            tool_name="read_file",
            summary="read_file(z.txt)",
            card_output="… output limit reached",
            clipped_digest=output_digest("some big text"),
            status="finished",
        )
    ]
    live, _ = _project_pair(
        tmp_path,
        json.dumps({"output": "some big text\nsummary\n"}),
        calls=limit_row,
        emit_live_children=True,
    )
    assert _text(live[-1]) == "some big text\nsummary"
