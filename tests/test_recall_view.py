"""Recall card contracts across Code Mode's result, print and mixed envelopes."""

import json
from pathlib import Path

import pytest
from ag_ui.core import ToolCallResultEvent
from textual.app import App

from py_agent.interfaces.acp.events import Projection
from py_agent.interfaces.tui.tools.code_output import script_output
from py_agent.interfaces.tui.tools.split_cards import CodeModeCard, NestedCard
from py_agent.plugins.recall_view import (
    HISTORY,
    READ,
    SEARCH,
    recall_details,
    recall_title,
    without_recall_echoes,
)
from py_agent.plugins.tool_activity import CODE_GROUP, CodeCall, CodeGroup, output_digest


def test_recall_snippets_are_readable() -> None:
    assert recall_title(HISTORY, {"query": "new\n fact"}) == 'recall "new fact"'
    assert recall_title(SEARCH, {}) == "recall tools"
    assert recall_title(READ, {"seq": 2}) == "recall result #2"
    assert recall_title(HISTORY, {"query": "Q" * 70}).endswith('…"')
    assert recall_details(HISTORY, "No matches for x") == ("no matches", "")
    assert recall_details(READ, None) == ("unavailable", "")
    rows = [
        "User: codename IMPALA",
        'Tool Call [run_code]: {"code": "print(123)"}',
        'Tool [run_code]: {"result": "fan"}',
        'Tool [run_code]: {"broken": ...',
        "Tool [run_code]: [12]",
        "Tool [run_code]: 77",
    ]
    body = "\n\n---\n\n".join(f"[score: 1.0 | run: abc]\n[1] {text}" for text in rows)
    label, details = recall_details(HISTORY, "Found 6 match(es)\n\n" + body)
    assert label == "6 matches"
    assert details.split("\n\n") == [
        rows[0],
        "run_code · print(123)",
        "run_code · fan",
        "run_code",
        "run_code",
        "run_code · 77",
    ]
    assert recall_details(SEARCH, {"matches": [], "unsearched_entries": 4}) == (
        "no matches · recent results only",
        "",
    )


def test_only_exact_recall_echoes_are_hidden() -> None:
    item = {"total_entries": 0, "matches": []}
    plain = "Found 1 match(es)\n\n[run: id]\n[0] User: word"
    rows = [
        CodeCall(
            tool_name=tool,
            tool_call_id=tool,
            summary="recall",
            clipped_digest=output_digest(str(result)),
            echo_chars=len(str(result)),
        )
        for tool, result in ((SEARCH, item), (HISTORY, plain))
    ]
    for raw in (
        json.dumps(item),
        json.dumps({"result": [plain, item]}),
        plain,
        str(item) + "\n",
        json.dumps({"output": plain + "\n", "result": item}),
    ):
        assert script_output(raw, rows) == ""
    assert script_output(json.dumps({"output": "original\n", "result": item}), rows) == "original"
    rows.append(
        CodeCall(
            tool_call_id="other",
            tool_name="read_file",
            summary="read README",
            card_output="Read me",
        )
    )
    combined = json.dumps({"output": f"title\n{item}\n{plain}\nend\n"})
    assert script_output(combined, rows) == "title\nend"
    assert not without_recall_echoes(json.dumps({"output": f"{item}\n{plain}\n"}), rows)
    assert "other" in script_output(json.dumps([item, "other"]), rows)
    assert without_recall_echoes("independent", rows) == "independent"
    assert "failure" in without_recall_echoes(json.dumps({"error": "failure"}), rows)


def test_acp_respects_malformed_group_fallback(tmp_path: Path) -> None:
    event = ToolCallResultEvent(
        message_id="msg", tool_call_id="id", content="ok", metadata={CODE_GROUP: "invalid"}
    )
    assert "ok" in str(list(Projection(tmp_path).event(event)))


@pytest.mark.tui
async def test_recall_ctrl_o_and_replay() -> None:
    raw = {"seq": 4, "tool_name": "read_file", "text": "sunflower"}
    row = CodeCall(
        tool_call_id="c__1",
        tool_name=READ,
        summary="recall result #4 · read_file",
        card_output="sunflower",
        status="finished",
        clipped_digest=output_digest(str(raw)),
    )
    app = App()
    async with app.run_test(size=(60, 18)) as pilot:
        card = CodeModeCard("c", renderers={}, expanded=False)
        await app.mount(card)
        card.set_result(
            json.dumps(raw),
            metadata={CODE_GROUP: CodeGroup(calls=[row], elapsed=1).model_dump()},
            replayed=True,
        )
        await pilot.pause()
        child = app.query_one(NestedCard)
        assert "✓ recall result #4" in str(child._header_view.content)
        assert not child._result_view.display
        assert not card._full_result
        card.set_expanded(expanded=True)
        await pilot.pause()
        assert child._result_view.display
        assert str(child._result_view.content) == "sunflower"
