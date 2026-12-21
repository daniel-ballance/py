"""Quarantined upstream workarounds: each keeps reading the library text it was written for."""

from types import MappingProxyType

import pytest
from pydantic_ai import RunContext, ToolReturn
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.tool_output_limits import Band, LocalFileOverflowStore, Spill
from textual.content import Content, Span
from textual.style import Style

from py_agent._shims.code_mode_catalog import SHELL_DESCRIPTION, catalog_description
from py_agent._shims.code_mode_description import brief_run_code_description
from py_agent._shims.code_mode_spill_reader import FileReadSpills, point_hint_at_read_file
from py_agent._shims.conversation_search_text import hit_body, search_hits
from py_agent._shims.harness_file_text import (
    drop_content_hash,
    drop_leading_banner,
    is_missing_path,
    read_banner_path,
)
from py_agent._shims.harness_shell_text import (
    compact_shell_text,
    final_exit_code,
    is_shell_handle_line,
    split_shell_result,
)
from py_agent._shims.model_http_error_text import parse_model_http_error
from py_agent._shims.textual_ansi_keys import extra_ansi_sequence
from py_agent._shims.textual_osc8_links import add_osc8_links

STATE_HANDLES = (
    "PID: 7 (supervisor; use `kill -- -7` to stop the whole process tree)\n"
    "Output: /home/u/.py/state/workspaces/w-1/harness/shell/ab12/output.log\n"
    "Status: /home/u/.py/state/workspaces/w-1/harness/shell/ab12/status.json\n"
)


def test_shell_handles_are_found_wherever_the_job_directory_lives():
    finished = "made\n" + STATE_HANDLES + '{"pid": 7, "exit_code": 3}'
    assert compact_shell_text(finished) == 'made\n{"pid": 7, "exit_code": 3}'
    assert split_shell_result(finished) == ("made", 3)
    assert all(is_shell_handle_line(line) for line in STATE_HANDLES.splitlines())
    assert final_exit_code(finished) == 3
    assert final_exit_code("made") is None


def test_command_output_that_only_looks_like_a_handle_is_kept():
    printed = 'Output: report ready\nStatus: green\n{"exit_code": null}'
    assert not is_shell_handle_line("Output: report ready")
    assert not is_shell_handle_line("Status: /tmp/shell/x/notes.txt")
    assert split_shell_result(printed) == (printed, None)
    partial = '{"exit_code":'
    assert split_shell_result(partial) == (partial, None)


@pytest.mark.parametrize("click", ["link(invalid)", "link('')", "link(3)"])
def test_invalid_click_actions_leave_the_link_untouched(click):
    original = Content("url", spans=[Span(0, 3, Style.from_meta({"@click": click}))])
    assert add_osc8_links(original) is original


def test_file_results_lose_banners_hashes_and_report_misses():
    assert read_banner_path("[src/a.py | 2 lines | hash:ab12]") == "src/a.py"
    assert read_banner_path("[not a banner]") is None
    assert drop_content_hash("Edited a.py. [hash:ff00]") == "Edited a.py."
    assert drop_leading_banner("[a.py | 1 line | hash:1]\nx = 1") == "x = 1"
    assert is_missing_path("a.py", "Path not found: a.py")
    assert not is_missing_path("a.py", "Path not found: b.py")


def test_conversation_search_hits_split_into_tool_and_message_bodies():
    result = "Found 2 match(es) for 'x':\n\n[1] user\nplain words\n\n---\n\n[2] t\nTool [grep]: {}"
    first, second = search_hits(result)
    assert hit_body(first) == (None, "plain words")
    assert hit_body(second) == ("grep", "{}")
    assert search_hits("No matches for x") == []


def test_provider_http_errors_parse_only_with_a_literal_body():
    text = "status_code: 404, model_name: gpt-x, body: {'error': {'code': 'model_not_found'}}"
    assert parse_model_http_error(text) == ("404", {"error": {"code": "model_not_found"}})
    assert parse_model_http_error("status_code: 500, model_name: m, body: {oops}") is None
    assert parse_model_http_error("connection reset") is None


def test_extra_escape_sequence_leaves_read_only_and_taken_tables_alone():
    with extra_ansi_sequence("\x1bX", ("alt+x",), MappingProxyType({})):
        pass
    table: dict[str, object] = {"\x1bX": ("other",)}
    with extra_ansi_sequence("\x1bX", ("alt+x",), table):
        assert table["\x1bX"] == ("other",)
    assert table == {"\x1bX": ("other",)}


HARNESS_SHELL = (
    "Run a shell command and return its output.\n\nForeground (the default) waits up to "
    "`timeout` seconds (at most 270) and\nreturns the command's combined stdout/stderr inline "
    "(the last ~16 KB; any\nearlier output is marked as truncated), then the PID, log path, "
    "status file\nand exit status. A command that finished in the foreground needs no further"
    "\nreads: do not open its log or status file. Chain related commands in one\ncall (e.g. "
    "`cmd1; cmd2`); read files with `read_file`, not `cat`, since long\noutput is truncated. "
    "Background mode returns the handles\nimmediately; only for background jobs, a foreground "
    "command still running\nat its timeout, or truncated long output, read the log or status "
    "file (e.g.\n`tail` in a later shell call) and stop the process with `kill` and the\n"
    "returned PID. No notification arrives when a background job finishes."
)


def test_catalog_text_is_plain_and_matches_what_py_returns():
    xml = (
        "<summary>Read.</summary>\n<returns>\n<type>str</type>\n"
        "<description>Text.</description>\n</returns>"
    )
    assert catalog_description("read_file", xml) == "Read.\n\nReturns: Text."
    assert catalog_description("read_file", "Plain.") == "Plain."
    assert catalog_description("read_file", None) is None
    assert catalog_description("shell", HARNESS_SHELL) == SHELL_DESCRIPTION
    assert catalog_description("shell", HARNESS_SHELL + " Changed.") == HARNESS_SHELL + " Changed."


def test_run_code_description_keeps_the_modules_and_skips_other_sandboxes():
    default = (
        "Write and run Python.\n- **Importable standard library modules**: `sys`, `os.path`. "
        "Import them.\n- **No filesystem, environment, or clock**: none."
    )
    brief = brief_run_code_description(default)
    assert "modules, imported before use: sys, os.path." in brief
    assert len(brief) < len(default) * 4
    with_os = default.replace("No filesystem, environment, or clock", "Configured OS access")
    assert brief_run_code_description(with_os) == with_os


def test_spill_hint_names_read_file():
    marker = (
        "[Tool output too large (9 chars); stored to handle '/s/x.0'. Read it with "
        "read_tool_result(handle='/s/x.0', offset=0, limit=200, from_end=False, pattern=None).]"
    )
    assert point_hint_at_read_file(marker).endswith("Read it with read_file(path='/s/x.0').]")
    assert point_hint_at_read_file("plain") == "plain"


@pytest.mark.parametrize("wrapped", [False, True])
async def test_file_read_spills_has_no_reader_tools(tmp_path, wrapped):
    limits = FileReadSpills(
        bands=[Band(over=10, action=Spill())], store=LocalFileOverflowStore(base_dir=tmp_path)
    )
    assert limits.get_toolset() is None
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id="r")
    value = "x" * 50
    result = ToolReturn(return_value=value, content=value) if wrapped else value
    reduced = await limits.after_tool_execute(
        ctx,
        call=ToolCallPart("run_code", {}, tool_call_id="c"),
        tool_def=ToolDefinition(name="run_code"),
        args={},
        result=result,
    )
    assert isinstance(reduced, ToolReturn)
    assert "Read it with read_file(path='r/c.0')." in str(reduced.return_value)
    assert "read_tool_result" not in str(reduced.content)
    assert (
        await limits.after_tool_execute(
            ctx,
            call=ToolCallPart("run_code", {}),
            tool_def=ToolDefinition(name="run_code"),
            args={},
            result="short",
        )
        == "short"
    )
