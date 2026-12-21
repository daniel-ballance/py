"""Quarantined upstream workarounds: each keeps reading the library text it was written for."""

from types import MappingProxyType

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
