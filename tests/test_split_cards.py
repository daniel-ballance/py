"""Code Mode groups in a real Textual app, with parallel and replayed activity."""

import json

import pytest
from textual.app import App

from py_agent.interfaces.tui.tools.code_output import numbered_diff, script_output
from py_agent.interfaces.tui.tools.format import nested_edit_body
from py_agent.interfaces.tui.tools.split_cards import CodeModeCard, NestedCard, tool_card
from py_agent.plugins import ToolRenderer
from py_agent.plugins.tool_activity import CODE_GROUP, CodeCall, CodeGroup, output_digest
from py_agent.protocol import ACTIVITY_PANEL_CHANGE


def _read(i: int) -> CodeCall:
    return CodeCall(
        tool_call_id=f"code__{i}",
        tool_name="read_file",
        summary=f"read_file({i}.py)",
        card_args={"path": f"{i}.py"},
        card_output=f"read {i}",
        status="finished",
    )


def _arrive(group: CodeModeCard, row: CodeCall) -> None:
    group.record_nested_activity(
        row.summary, row.status, {"parentCallId": "code", **row.model_dump()}
    )


@pytest.mark.tui
async def test_late_finishes_do_not_reorder_live_or_replayed_cards() -> None:
    app = App()
    async with app.run_test() as pilot:
        group = CodeModeCard("code", expanded=False, renderers={})
        await app.mount(group)
        group.append_args('{"code":"await asyncio.gather(a(), b())"}')
        await group.finalize_args()
        group._tick_elapsed()
        for index in (2, 1):
            _arrive(group, _read(index).model_copy(update={"status": "started"}))
        group._tick_elapsed()
        second = group.query(NestedCard).last()
        _arrive(group, _read(2))
        _arrive(group, _read(1))
        assert group.query(NestedCard).last() is second
        await pilot.pause()
        first = group.query(NestedCard).first()
        assert not first._result_view.display
        await pilot.click(first)
        await pilot.pause()
        assert first._result_view.display
        assert not group._expanded
        saved = CodeGroup(calls=[_read(1), _read(2)], elapsed=0.8)
        metadata = {CODE_GROUP: saved.model_dump()}
        replay = CodeModeCard("code", expanded=False, renderers={})
        await app.mount(replay)
        for card in (group, replay):
            card.set_result('["read 1","read 2"]', metadata=metadata, replayed=card is replay)
            card.set_expanded(expanded=True)
            assert tuple(c.row.order for c in card.query(NestedCard)) == (1, 2)
            assert not card._result_view.display
            assert "codemode · 2 calls · 0.8s" in str(card._header_view.render())
        assert "await asyncio" in str(group._header_view.render())


@pytest.mark.tui
async def test_forty_calls_stay_bounded_and_each_outcome_is_reachable() -> None:
    app = App()
    async with app.run_test():
        group = CodeModeCard("code", expanded=False, renderers={})
        await app.mount(group)
        for i in range(1, 41):
            row = _read(i)
            if i == 39:
                row.status = "failed"
            _arrive(group, row)
        group.set_result("42")
        assert len(group.query(NestedCard)) == 4
        assert "+36 more calls · 1 failed" in str(group._activity_view.render())
        assert "Script output\n42" in str(group._result_view.render())
        group.set_expanded(expanded=True)
        assert [c.row.order for c in group.query(NestedCard)] == list(range(1, 41))
        failed = group.query(NestedCard)[38]
        assert failed.has_class("tool-error")
        assert "✗" in str(failed._header_view.render())
        assert not failed._footer_view.display
        group.set_expanded(expanded=False)
        assert sum(c.display for c in group.query(NestedCard)) == 4


@pytest.mark.tui
async def test_script_cancellation_preserves_completed_children_and_plugin_labels() -> None:
    app = App()
    async with app.run_test() as pilot:
        renderer = ToolRenderer("web_search", lambda _n, _args: "Search", compact=True)
        group = CodeModeCard("code", expanded=False, renderers={"web_search": renderer})
        await app.mount(group)
        _arrive(
            group,
            CodeCall(
                tool_call_id="code__1",
                tool_name="web_search",
                summary="Search  guides",
                status="finished",
            ),
        )
        _arrive(
            group,
            CodeCall(
                tool_call_id="code__2",
                tool_name="shell",
                summary="shell(sleep 5)",
                card_args={"command": "sleep 5"},
            ),
        )
        group.set_result("", outcome="interrupted")
        await pilot.pause()
        finished, stopped = group.query(NestedCard)
        assert "✓ Search  guides" in str(finished._header_view.render())
        assert finished.has_class("tool-done")
        assert "interrupted" in str(stopped._footer_view.render())
        assert stopped.has_class("tool-neutral")
        assert "interrupted" in str(stopped._header_view.render())
        assert not group._result_view.display
        assert stopped._elapsed_timer is None
        assert group._elapsed_timer is None


@pytest.mark.tui
async def test_panel_summary_and_fallback_diff_do_not_hide_the_group() -> None:
    app = App()
    async with app.run_test():
        group = CodeModeCard("code", expanded=False, renderers={})
        await app.mount(group)
        _arrive(
            group,
            CodeCall(
                tool_call_id="code__1",
                tool_name="edit_file",
                status="finished",
                summary="edit_file(a)",
                card_args={"path": "a"},
                edits=[{"old_text": "x", "new_text": "y"}],
            ),
        )
        _arrive(
            group,
            CodeCall(
                tool_call_id="code__2",
                tool_name="read_file",
                status="finished",
                summary="read_file(b)",
                card_args={"path": "b"},
                missing=True,
                card_output="Path not found: b",
            ),
        )
        group.set_result(
            "12",
            metadata={
                ACTIVITY_PANEL_CHANGE: {"summary": "Updated", "detail": "details", "compact": True}
            },
        )
        assert "codemode" in str(group._header_view.render())
        assert "Updated" in str(group._change_view.render())
        edit = str(group.query(NestedCard).first()._result_view.render())
        assert "+y" in edit
        assert "Line numbers unavailable" in edit
        assert group.query(NestedCard).last().has_class("tool-neutral")


@pytest.mark.tui
async def test_pure_script_and_malformed_activity_keep_the_ordinary_result() -> None:
    app = App()
    async with app.run_test():
        card = tool_card("run_code", "c", {}, expanded=False)
        await app.mount(card)
        card.record_nested_activity("bad", "finished", {"parentCallId": "c"})
        card.set_result("42", metadata={CODE_GROUP: {"calls": "invalid"}})
        assert "42" in str(card._result_view.render())
        assert not list(card.query(NestedCard))


def _file(i: int) -> CodeCall:
    return _read(i).model_copy(update={"card_output": f"first {i}\nlast {i}"})


def test_program_output_omits_whole_echoes_and_preserves_distinct_values() -> None:
    rows = [_file(1), _file(2)]
    values = [r.card_output for r in rows]
    for text in [
        values[0],
        json.dumps(values),
        json.dumps({"result": values}),
        json.dumps({"output": str(values) + "\n"}),
        json.dumps({"output": f"{values[0]}\n{values[1]}\n"}),
    ]:
        assert script_output(text, rows) == ""
    printed = {"output": f"    header\n{values[0]}\n    footer\n"}
    assert script_output(json.dumps(printed), rows) == "    header\n    footer"
    mixed = script_output(json.dumps({**printed, "result": [*values, "unique"]}), rows)
    assert mixed.startswith("    header\n    footer\n")
    assert mixed.count("(shown above)") == 2
    assert mixed.endswith("unique")
    assert script_output(json.dumps({"output": f"{values[0]}\n", "result": 42}), rows) == "42"
    assert script_output(json.dumps({"error": values[0]}), rows) == f"Error: {values[0]}"
    assert script_output("keep this", rows) == "keep this"
    assert script_output("[]", rows) == "[]"
    assert script_output('{"result":{"a":"b"}}', rows) == '{\n  "a": "b"\n}'


def test_keyed_tool_echoes_keep_every_script_field_and_error() -> None:
    rows = [_file(1), _file(2)]
    one, two = (row.card_output for row in rows)
    mapped = {"a.py": one, "b.py": two}
    assert not script_output(json.dumps(mapped), rows)
    assert script_output(json.dumps({"output": "header\n", "result": mapped}), rows) == "header"
    own = {"bytes": 8, "derived": f"{one} plus a note", "notes": [two]}
    result = script_output(json.dumps({"result": {**mapped, **own}}), rows)
    assert json.loads(result) == {"a.py": "(shown above)", "b.py": "(shown above)", **own}
    failed = script_output(json.dumps({"result": mapped, "error": one}), rows)
    assert failed == f"Error: {one}"
    assert json.loads(script_output(json.dumps([one, 42]), rows)) == ["(shown above)", 42]


def _short(key: int, output: str) -> CodeCall:
    return CodeCall(
        tool_call_id=f"code__{key}",
        tool_name="shell",
        summary="shell(run)",
        card_output=output,
        status="finished",
    )


@pytest.mark.parametrize(
    "value",
    [
        {"tests": "ok", "failures": "3", "seconds": 12},
        {"passed": "ok"},
        ["ok", 3, "bad"],
        {"3": ["ok"]},
    ],
)
def test_returned_values_that_resemble_short_tool_output_are_kept(value: object) -> None:
    rows = [_short(1, "ok"), _short(2, "3")]
    assert json.loads(script_output(json.dumps(value), rows)) == value
    assert json.loads(script_output(json.dumps({"result": value}), rows)) == value


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"output": "total:\n3\nok\n"}, "total:\n3\nok"),
        ({"output": "3\n", "result": 12}, "3\n12"),
        ({"output": "checked\n", "result": "ok"}, "checked\nok"),
        ({"output": "ok\n"}, ""),
        ({"result": "3"}, ""),
        ({"output": "ok\n3\n"}, ""),
        ({"result": ["ok", "3"]}, ""),
    ],
)
def test_short_output_is_hidden_only_when_it_is_all_the_script_produced(
    raw: dict[str, object], expected: str
) -> None:
    assert script_output(json.dumps(raw), [_short(1, "ok"), _short(2, "3")]) == expected


def test_numbered_hunks_use_the_file_position_and_cap_collapsed_diffs() -> None:
    patch = (
        "--- a/x\n+++ b/x\n@@ -6,2 +6,3 @@\n context\n-old\n+new\n+extra\n"
        "@@ -50,1 +51,3 @@\n-z\n+a\n+b\n+c"
    )
    full = numbered_diff(patch, expanded=True).plain
    assert "6  context" in full
    assert "7 -old" in full
    assert "50 -z" in full
    assert "53 +c" in full
    assert "1 more line" in numbered_diff(patch, expanded=False).plain


def test_clipped_echo_requires_matching_entire_source() -> None:
    row = _read(1)
    row.clipped_digest = output_digest("123456end")
    row.card_output = "… earlier output omitted\nend"
    assert script_output("123456end", [row]) == ""
    assert script_output("prefix123456end", [row]) == "prefix123456end"
    assert script_output("abcdefend", [row]) == "abcdefend"
    row.card_output = "123456\n… later output omitted"
    assert script_output('{"result":"123456end"}', [row]) == ""


@pytest.mark.tui
async def test_expanded_shell_keeps_final_line_and_pure_code_keeps_timing() -> None:
    app = App()
    async with app.run_test():
        pure = CodeModeCard("p", expanded=False, renderers={})
        group = CodeModeCard("code", expanded=False, renderers={})
        await app.mount(pure, group)
        pure.set_result("5050", metadata={CODE_GROUP: {"calls": [], "elapsed": 0.4}}, replayed=True)
        assert "0.4s" in str(pure._footer_view.render())
        output = "\n".join(str(i) for i in range(1, 1001))
        _arrive(
            group,
            CodeCall(
                tool_call_id="code__1",
                tool_name="shell",
                summary="shell(seq 1 1000)",
                card_args={"command": "seq 1 1000"},
                status="finished",
                card_output=output,
            ),
        )
        group.set_result(output)
        group.set_expanded(expanded=True)
        assert str(group.query_one(NestedCard)._result_view.render()) == output


def test_legacy_edit_excerpt_never_invents_coordinates() -> None:
    assert not nested_edit_body([], expanded=False)
    body = nested_edit_body(["+example"] * 50, expanded=False).plain
    assert "ctrl+o" in body
    assert "Line numbers unavailable" in body


@pytest.mark.tui
async def test_child_timing_preserves_command_and_skips_fast_calls() -> None:
    app = App()
    async with app.run_test(size=(60, 18)):
        row = CodeCall(
            tool_name="shell",
            tool_call_id="code__1",
            card_args={"command": "sleep 3"},
            summary="shell(sleep 3)",
            status="finished",
            elapsed=3.125,
        )
        child = NestedCard(row, expanded=False, renderer=None)
        await app.mount(child)
        assert str(child._header_view.render()).splitlines() == ["✓ shell · 3.1s", "$ sleep 3"]
        child.show_call(row.model_copy(update={"elapsed": 0.015}))
        assert "0.1s" not in str(child._header_view.render())
        child.set_expanded(expanded=True)
        assert "<0.1s" in str(child._header_view.render())
