"""Tests for Track 3 TUI visual polish: indicators, Pi tool renderers, diffs, and chrome."""

import asyncio
import json

import pytest
from textual.app import App, ComposeResult
from textual.content import Content

from py_agent.interfaces.tui.chrome.chrome import (
    FooterRenderData,
    build_footer_content,
    build_welcome_content,
)
from py_agent.interfaces.tui.chrome.indicators import (
    SPINNER_FRAMES,
    PendingQueueStrip,
    WorkingIndicator,
    detect_tool_error,
    format_elapsed,
    render_unified_diff,
)
from py_agent.interfaces.tui.prompts.approvals import approval_body
from py_agent.interfaces.tui.tools.card import ToolCallCard
from py_agent.interfaces.tui.tools.display import (
    clean_tool_result,
    code_mode_text,
    humanize_activity,
    humanize_run_error,
    strip_framework_text,
)
from py_agent.interfaces.tui.transcript.lifecycle import settle_unfinished_tool_cards
from py_agent.protocol import ACTIVITY_CODE_MODE_TOOL


class _IndicatorHarnessApp(App[None]):
    """Minimal Textual app for testing mounted WorkingIndicator, queue strip, and tool cards."""

    def __init__(self, *widgets: WorkingIndicator | PendingQueueStrip | ToolCallCard) -> None:
        super().__init__()
        self._widgets = widgets

    def compose(self) -> ComposeResult:
        yield from self._widgets


def test_format_elapsed_formats_sub_minute_and_minute_durations() -> None:
    assert format_elapsed(-1.5) == "0.0s"
    assert format_elapsed(0.4) == "0.4s"
    assert format_elapsed(12.34) == "12.3s"
    assert format_elapsed(60.0) == "1m 00s"
    assert format_elapsed(65.2) == "1m 05s"
    assert format_elapsed(125.9) == "2m 05s"


@pytest.mark.tui
async def test_working_indicator_starts_ticks_changes_phase_and_stops() -> None:
    indicator = WorkingIndicator()
    assert indicator.display is False
    assert indicator.id == "working-indicator"
    assert indicator.can_focus is False

    app = _IndicatorHarnessApp(indicator)
    async with app.run_test(size=(80, 12)) as pilot:
        indicator.start("Thinking")
        await pilot.pause()
        assert indicator.display is True
        initial_text = str(indicator.render())
        assert initial_text.startswith(f"{SPINNER_FRAMES[0]} Thinking · ")
        assert "(esc to cancel)" in initial_text

        indicator.set_phase("Running shell")
        await pilot.pause()
        assert "Running shell" in str(indicator.render())

        await asyncio.sleep(0.22)
        await pilot.pause()
        ticked_text = str(indicator.render())
        assert ticked_text[0] in SPINNER_FRAMES
        assert indicator._frame_idx > 0

        indicator.stop()
        await pilot.pause()
        assert indicator.display is False
        assert indicator._timer is None


@pytest.mark.tui
async def test_pending_queue_strip_shows_up_to_two_previews_and_hides_when_empty() -> None:
    strip = PendingQueueStrip()
    assert strip.display is False
    assert strip.id == "pending-queue-strip"

    app = _IndicatorHarnessApp(strip)
    async with app.run_test(size=(90, 12)) as pilot:
        strip.update_queue(
            [
                ("raw one", "First queued prompt\nwith newline"),
                ("raw two", "Second " + "x" * 100),
                ("raw three", "Third prompt"),
            ]
        )
        await pilot.pause()
        assert strip.display is True
        rendered = str(strip.render())
        assert "Queued #1: First queued prompt with newline" in rendered
        assert "Queued #2: Second " in rendered
        assert "…" in rendered
        assert "Queued #3" not in rendered
        assert "(+1 more)" in rendered
        assert "↳ alt+up to edit" in rendered

        strip.update_queue([])
        await pilot.pause()
        assert strip.display is False


async def test_tool_card_edit_file_renders_colored_unified_diff() -> None:
    card = ToolCallCard("edit_file", "tc-edit-1", collapsed=True)
    card.append_args(
        json.dumps(
            {
                "path": "src/app.py",
                "old_string": "x = 1\ny = 2\n",
                "new_string": "x = 1\ny = 99\n",
            }
        )
    )
    await card.finalize_args()

    header = str(card._header_view.render())
    assert header == "edit src/app.py"
    assert card._result_view.display is True

    diff_content = card._result_view.render()
    assert isinstance(diff_content, Content)
    assert "-y = 2" in diff_content.plain
    assert "+y = 99" in diff_content.plain
    assert "@@ line numbers unavailable @@" in diff_content.plain
    assert "@@ -1" not in diff_content.plain
    styles = {str(span.style) for span in diff_content.spans}
    assert "#9ece6a" in styles
    assert "#f7768e" in styles
    assert "#565f89" in styles

    alt_diff, total = render_unified_diff("a\nb\n", "a\nc\n", path="mod.py")
    assert total > 0
    assert "-b" in alt_diff.plain
    assert "+c" in alt_diff.plain

    card_alt = ToolCallCard("edit_file", "tc-edit-2", collapsed=True)
    card_alt.append_args(
        json.dumps({"path": "foo.py", "target": "old_val", "replacement": "new_val"})
    )
    await card_alt.finalize_args()
    assert "-old_val" in str(card_alt._result_view.render())
    assert "+new_val" in str(card_alt._result_view.render())


async def test_tool_card_write_file_highlights_and_truncates_compactly() -> None:
    lines = [f"value_{idx} = {idx}" for idx in range(1, 16)]
    card = ToolCallCard("write_file", "tc-write-1", collapsed=True)
    card.append_args(json.dumps({"path": "demo.py", "content": "\n".join(lines)}))
    await card.finalize_args()

    assert str(card._header_view.render()) == "write demo.py"
    collapsed_body = card._result_view.render()
    assert isinstance(collapsed_body, Content)
    assert "value_4 = 4" in collapsed_body.plain
    assert "value_5 = 5" not in collapsed_body.plain
    assert "(+11 more lines, 15 total · ctrl+o to expand)" in collapsed_body.plain
    assert len(collapsed_body.spans) > 0

    card.set_expanded(expanded=True)
    expanded_body = str(card._result_view.render())
    assert "value_15 = 15" in expanded_body
    assert "ctrl+o to collapse" in expanded_body

    card.set_expanded(expanded=False)
    assert "ctrl+o to expand" in str(card._result_view.render())


async def test_tool_card_read_grep_list_and_generic_arg_clipping() -> None:
    read_card = ToolCallCard("read_file", "tc-read-1", collapsed=True)
    read_card.append_args(json.dumps({"path": "src/main.py", "start_line": 10, "end_line": 25}))
    await read_card.finalize_args()
    assert str(read_card._header_view.render()) == "read src/main.py:10-25"

    read_card.set_result("\n".join(f"line {idx}" for idx in range(1, 13)))
    collapsed_read = str(read_card._result_view.render())
    assert "12 lines · ctrl+o to expand" in collapsed_read
    assert "line 12" not in collapsed_read

    read_card.set_expanded(expanded=True)
    expanded_read = str(read_card._result_view.render())
    assert "line 12" in expanded_read
    assert "ctrl+o to collapse" in expanded_read

    grep_card = ToolCallCard("grep", "tc-grep-1", collapsed=True)
    grep_card.append_args(json.dumps({"pattern": "TODO", "path": "src/"}))
    await grep_card.finalize_args()
    assert str(grep_card._header_view.render()) == "grep /TODO/ in src/"

    list_card = ToolCallCard("list_files", "tc-list-1", collapsed=True)
    list_card.append_args(json.dumps({"path": "src/py_agent"}))
    await list_card.finalize_args()
    assert str(list_card._header_view.render()) == "list src/py_agent"

    generic_card = ToolCallCard("custom_tool", "tc-gen-1", collapsed=True)
    generic_card.append_args(json.dumps({"payload": "z" * 400}))
    await generic_card.finalize_args()
    gen_header = str(generic_card._header_view.render())
    assert gen_header.startswith("custom_tool ")
    assert len(gen_header) <= len("custom_tool ") + 100
    assert gen_header.endswith("…")


async def test_tool_card_shell_tail_preview_keeps_error_lines_and_toggles() -> None:
    card = ToolCallCard("shell", "tc-sh-1", collapsed=True)
    card.append_args(json.dumps({"command": "pytest -q"}))
    await card.finalize_args()
    assert str(card._header_view.render()) == "shell\n$ pytest -q"

    output_lines = [f"step {idx}" for idx in range(1, 11)] + [
        "Traceback (most recent call last):",
        "AssertionError: boom at the end",
    ]
    card.set_result("\n".join(output_lines) + '\n{"exit_code": 1}')

    assert card.has_class("tool-error")
    collapsed_text = str(card._result_view.render())
    assert "… 8 earlier lines · ctrl+o to expand" in collapsed_text
    assert "AssertionError: boom at the end" in collapsed_text
    assert "step 1\n" not in collapsed_text

    card.set_expanded(expanded=True)
    expanded_text = str(card._result_view.render())
    assert "step 1" in expanded_text
    assert "AssertionError: boom at the end" in expanded_text
    assert "ctrl+o to collapse" in expanded_text


def test_tool_card_detects_non_shell_errors_and_is_error_flag() -> None:
    assert detect_tool_error("Error: permission denied") is True
    assert detect_tool_error("Traceback (most recent call last):\n  boom") is True
    assert detect_tool_error('{"error": "not found"}') is True
    assert detect_tool_error('{"ok": true, "value": 42}') is False

    err_card = ToolCallCard("read_file", "tc-err-1", collapsed=True)
    err_card.set_result("Error: file missing")
    assert err_card.has_class("tool-error")
    assert "Error · Took " in str(err_card._footer_view.render())

    json_err_card = ToolCallCard("custom_api", "tc-err-2", collapsed=True)
    json_err_card.set_result('{"error": "rate limit"}')
    assert json_err_card.has_class("tool-error")

    explicit_err_card = ToolCallCard("custom_api", "tc-err-3", collapsed=True)
    explicit_err_card.set_result("plain failure message", is_error=True)
    assert explicit_err_card.has_class("tool-error")

    ok_card = ToolCallCard("custom_api", "tc-ok-1", collapsed=True)
    ok_card.set_result("all good")
    assert ok_card.has_class("tool-done")
    assert not ok_card.has_class("tool-error")


@pytest.mark.tui
async def test_tool_card_live_elapsed_ticker_runs_and_stops_on_result() -> None:
    card = ToolCallCard("shell", "tc-tick-1", collapsed=True)
    app = _IndicatorHarnessApp(card)
    async with app.run_test(size=(80, 12)) as pilot:
        await pilot.pause()
        assert card._elapsed_timer is not None
        card._tick_elapsed()
        await pilot.pause()
        assert str(card._footer_view.render()).startswith("Elapsed ")

        card.set_result("done")
        await pilot.pause()
        assert card._elapsed_timer is None
        assert str(card._footer_view.render()).startswith("Took ")


def test_nested_activity_labels_read_like_direct_tool_headers() -> None:
    assert humanize_activity("read_file(src/calc.py)") == "read src/calc.py"
    assert humanize_activity("edit_file(src/calc.py)") == "edit src/calc.py"
    assert humanize_activity("shell(make test)") == "$ make test"
    assert humanize_activity("write_plan(2 items)") == "write_plan(2 items)"
    assert humanize_activity("Plan created · 2/4 resolved") == "Plan created · 2/4 resolved"


def test_content_hashes_stay_out_of_displayed_tool_results() -> None:
    raw = "[src/calc.py | 10 lines | hash:d6c2bfecd6ab]\n1  x = 1\nEdited src/calc.py. [hash:31466]"
    assert strip_framework_text(raw) == "1  x = 1\nEdited src/calc.py."
    gutter = "[a.py | 2 lines | hash:abc]\n     1\tx = 1\n     2\ty = 2"
    assert strip_framework_text(gutter).splitlines()[0] == "     1\tx = 1"


def _shown_code_mode_result(raw: str) -> str:
    return clean_tool_result("run_code", code_mode_text(raw))


def test_code_mode_list_results_render_as_labelled_text_blocks_not_json() -> None:
    reads = ["[a.py | 1 line | hash:abc123]\n1\tx = 1", "[b.py | 1 line | hash:def456]\n1\ty"]
    labelled = "a.py\n1\tx = 1\n\nb.py\n1\ty"
    assert _shown_code_mode_result(json.dumps(reads)) == labelled
    assert _shown_code_mode_result(json.dumps({"result": reads})) == labelled
    printed = json.dumps({"output": "checked\n", "result": reads, "error": "late"})
    assert _shown_code_mode_result(printed) == f"checked\n{labelled}\nError: late"
    assert _shown_code_mode_result(json.dumps({"output": None, "result": reads})) == labelled
    assert _shown_code_mode_result(json.dumps(["plain", "text"])) == "plain\n\ntext"
    assert _shown_code_mode_result("[1, 2]") == "[1, 2]"
    assert _shown_code_mode_result(json.dumps({"output": "hi", "result": 3})) == "hi\n3"
    assert _shown_code_mode_result("not json") == "not json"


def test_code_mode_keeps_indentation_for_printed_and_returned_shell_output() -> None:
    block = "    first\n    second"
    printed = {"output": f"\n{block}\n"}
    assert _shown_code_mode_result(json.dumps(printed)) == block
    assert _shown_code_mode_result(json.dumps({"result": block})) == block
    assert _shown_code_mode_result(json.dumps([block, "end"])) == f"{block}\n\nend"
    assert _shown_code_mode_result(json.dumps({**printed, "result": "end"})) == f"{block}\nend"
    mixed = json.dumps({**printed, "result": [block, "end"], "error": "late"})
    assert _shown_code_mode_result(mixed) == f"{block}\n{block}\n\nend\nError: late"


@pytest.mark.tui
async def test_interrupted_code_mode_card_is_neutral_and_marks_unfinished_calls() -> None:
    card = ToolCallCard("run_code", "tc-int-1", collapsed=True)
    app = _IndicatorHarnessApp(card)
    async with app.run_test(size=(80, 12)) as pilot:
        card.append_args(json.dumps({"code": "await shell(command='sleep 9')"}))
        await card.finalize_args()
        card.record_nested_activity("shell(sleep 9)", "started")
        assert "▸ $ sleep 9" in str(card._activity_view.render())
        card.set_result("interrupted", outcome="interrupted")
        await pilot.pause()
        assert card.has_class("tool-neutral")
        assert not card.has_class("tool-done")
        assert "✗ $ sleep 9" in str(card._activity_view.render())
        assert "interrupted" in str(card._footer_view.render())


@pytest.mark.tui
async def test_declined_question_reads_as_declined_not_answered() -> None:
    card = ToolCallCard("ask_user_question", "tc-q-1", collapsed=True)
    app = _IndicatorHarnessApp(card)
    async with app.run_test(size=(80, 12)) as pilot:
        card.set_result(
            "The user declined to answer. Continue without the answer, or ask differently."
        )
        await pilot.pause()
        assert str(card._result_view.render()) == "Declined"
        assert str(card._footer_view.render()) == "Declined"
        assert not card._footer_view.display
        assert card.has_class("tool-neutral")


def test_footer_session_label_progressive_narrowing_and_thinking_off() -> None:
    data = FooterRenderData(
        workspace="/workspace/my-project",
        model="anthropic:claude-opus-4-7",
        reasoning="high",
        thread_id="s-1234",
        running=False,
        input_tokens=12_400,
        output_tokens=3_200,
        cached_input_tokens=8_000,
        context_fraction=0.42,
        context_window_tokens=200_000,
        queued_count=0,
        plugin_badges=("(main)",),
        session_label="auth-refactor",
    )

    wide = build_footer_content(data, width=110).plain.splitlines()
    assert len(wide) == 2
    assert "/workspace/my-project (main) • auth-refactor" in wide[0]
    assert "(anthropic) claude-opus-4-7 • high" in wide[1]

    mid = build_footer_content(data, width=68).plain.splitlines()
    assert len(mid[1]) <= 68
    assert "(anthropic)" not in mid[1]
    assert "claude-opus-4-7 • high" in mid[1]

    narrow = build_footer_content(data, width=36).plain.splitlines()
    assert len(narrow[0]) <= 36
    assert len(narrow[1]) <= 36
    assert "…" in narrow[1]

    off_data = FooterRenderData(
        workspace="/workspace/demo",
        model="openai:gpt-5.4",
        reasoning="off",
        thread_id="s-off",
        running=False,
        input_tokens=0,
        output_tokens=0,
        cached_input_tokens=0,
        context_fraction=None,
        context_window_tokens=None,
        queued_count=0,
    )
    off_lines = build_footer_content(off_data, width=100).plain.splitlines()
    assert "(openai) gpt-5.4 • thinking off" in off_lines[1]


def test_welcome_content_includes_updated_pi_keybinding_hints() -> None:
    welcome = build_welcome_content(
        workspace="/workspace/demo", skills=("audit",), plugins=("git",)
    )
    plain = welcome.plain
    assert "esc interrupt · ctrl+c twice quit" in plain
    assert "ctrl+l model" in plain
    assert "audit" in plain
    assert "git" in plain


def test_approval_body_shows_diffs_and_commands_instead_of_json() -> None:
    edit = approval_body(
        "edit_file",
        {"path": "a.py", "replacements": [{"old_text": "x = 1", "new_text": "x = 2"}]},
    ).plain
    assert "-x = 1" in edit
    assert "+x = 2" in edit
    assert '"replacements"' not in edit
    assert approval_body("shell", {"command": "git push"}).plain == "$ git push"
    with_cwd = approval_body("shell", {"command": "make", "cwd": "src"}).plain
    assert with_cwd.startswith("$ make\n")
    assert '"cwd": "src"' in with_cwd
    assert '"q": 1' in approval_body("mcp_call", {"q": 1}).plain


@pytest.mark.tui
async def test_abandoned_card_stops_its_clock_and_reads_interrupted() -> None:
    card = ToolCallCard("run_code", "tc-abandon-1", collapsed=True)
    app = _IndicatorHarnessApp(card)
    async with app.run_test(size=(80, 12)) as pilot:
        await pilot.pause()
        settle_unfinished_tool_cards(app.screen)
        await pilot.pause()
        assert card._elapsed_timer is None
        assert card.has_class("tool-neutral")
        assert str(card._footer_view.render()).endswith("· interrupted")
        settle_unfinished_tool_cards(app.screen)
        assert str(card._footer_view.render()).count("interrupted") == 1


def test_provider_http_errors_lead_with_their_message() -> None:
    raw = (
        "status_code: 400, model_name: gpt-nope, body: {'type': 'invalid_request_error', "
        "'code': 'model_not_found', 'message': \"The 'gpt-nope' model is not supported.\"}"
    )
    assert humanize_run_error(raw) == (
        "The 'gpt-nope' model is not supported. (400 model_not_found)"
        " · ctrl+l to pick another model"
    )
    assert humanize_run_error("Synthetic failure [code]") == "Synthetic failure [code]"
    malformed = "status_code: 500, model_name: m, body: {'message': oops}"
    assert humanize_run_error(malformed) == malformed
    silent = "status_code: 500, model_name: m, body: {'code': 'x'}"
    assert humanize_run_error(silent) == silent


def test_welcome_resource_lists_wrap_with_a_hanging_indent() -> None:
    plugins = [f"plugin_{idx}" for idx in range(12)]
    rows = build_welcome_content(workspace="/w", skills=(), plugins=plugins, width=40).plain
    body = rows.split("[Plugins]\n", 1)[1].splitlines()
    assert len(body) > 1
    assert all(line.startswith("  ") and len(line) <= 40 for line in body)


def test_nested_edits_match_by_id_and_expand_without_repeating_the_status() -> None:
    label = "edit_file(a.py)"
    card = ToolCallCard("run_code", "outer", collapsed=True)
    for key in ("a", "b"):
        card.record_nested_activity(label, "started", {"toolCallId": key})
    pairs = [{"old_text": str(i), "new_text": str(i + 10)} for i in range(4)]
    card.record_nested_activity(label, "finished", {"toolCallId": "a", "edits": pairs})
    card.record_nested_activity(label, "finished", {"toolCallId": "b", "edits": pairs[:1]})
    card.set_result("Edited a.py.")
    assert card._result_view.display is False
    body = str(card._activity_view.render())
    assert body.count("edit a.py") == 2
    assert body.index("ctrl+o") < body.rindex("edit a.py")
    card.set_expanded(expanded=True)
    assert "+13" in str(card._activity_view.render())
    assert card._result_view.display is True
    card.set_expanded(expanded=False)
    assert card._result_view.display is False

    replay = ToolCallCard("run_code", "other", collapsed=True)
    replay.set_result(
        "extra output",
        replayed=True,
        metadata={
            ACTIVITY_CODE_MODE_TOOL: [
                "read_file(a.py)",
                {"summary": label, "edits": [None, {}, *pairs[:1]]},
            ]
        },
    )
    assert "read a.py" in str(replay._activity_view.render())
    assert "-0\n+10" in str(replay._activity_view.render())
    assert replay._result_view.display is True


def test_missing_nested_lookup_is_never_a_success_checkmark() -> None:
    label = "read_file(missing.txt)"
    row = {"summary": label, "missing": True}
    live = ToolCallCard("run_code", "a", collapsed=True)
    live.record_nested_activity(label, "started")
    live.record_nested_activity(label, "finished", row)
    live.set_result("done")
    replay = ToolCallCard("run_code", "b", collapsed=True)
    replay.set_result("done", replayed=True, metadata={ACTIVITY_CODE_MODE_TOOL: [row]})
    for card in (live, replay):
        assert str(card._activity_view.render()) == "✗ read missing.txt"
        assert card.has_class("tool-neutral")


def test_collapsed_code_mode_errors_show_the_cause_and_expand_to_the_traceback() -> None:
    card = ToolCallCard("run_code", "failure", collapsed=True)
    cause = "RuntimeError: Tool 'edit_file' call denied: write refused"
    trace = f"Runtime error:\nTraceback (most recent call last):\n  File x.py\n{cause}"
    card.set_result(trace, outcome="failed")
    assert str(card._result_view.render()) == cause + "\n(ctrl+o for traceback)"
    card.set_expanded(expanded=True)
    assert trace in str(card._result_view.render())
