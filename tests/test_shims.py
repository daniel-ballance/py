"""Quarantined upstream workarounds: each keeps reading the library text it was written for."""

import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest
from pydantic_ai import RunContext, ToolReturn
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ToolCallPart, UserPromptPart
from pydantic_ai.models import Model
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.profiles.anthropic import (
    anthropic_model_profile as upstream_anthropic_model_profile,
)
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness import FileSystem, ReportContextUsage, RequireVerification
from pydantic_ai_harness.compaction import resolve_context_window
from pydantic_ai_harness.tool_output_limits import Band, LocalFileOverflowStore, Spill
from textual.content import Content, Span
from textual.style import Style

from py_agent._shims.claude_agent_sdk.cli import find_bundled_claude_cli
from py_agent._shims.pydantic_ai_harness.code_mode_catalog import (
    SHELL_DESCRIPTION,
    catalog_description,
    plain_description,
    slim_tool_definition,
)
from py_agent._shims.pydantic_ai_harness.code_mode_description import brief_run_code_description
from py_agent._shims.pydantic_ai_harness.code_mode_spill_reader import (
    FileReadSpills,
    point_hint_at_read_file,
)
from py_agent._shims.pydantic_ai_harness.conversation_search_text import hit_body, search_hits
from py_agent._shims.pydantic_ai_harness.file_text import (
    drop_content_hash,
    drop_leading_banner,
    is_missing_path,
    read_banner_path,
)
from py_agent._shims.pydantic_ai_harness.shell_text import (
    compact_shell_text,
    final_exit_code,
    is_shell_handle_line,
    split_shell_result,
)
from py_agent._shims.pydantic_ai_harness.verification_state import verification_may_redirect
from py_agent._shims.pydantic_ai_slim.model_http_error_text import parse_model_http_error
from py_agent._shims.pydantic_ai_slim.private import (
    anthropic_5_6_profile_override,
    fallback_pricing_model,
    lookup_context_window,
)
from py_agent._shims.textual.ansi_keys import extra_ansi_sequence
from py_agent._shims.textual.osc8_links import add_osc8_links
from py_agent.config import PySettings
from py_agent.core.agent.providers import ProviderBindings
from py_agent.plugins import PluginRegistry
from py_agent.plugins.workspace import host_shell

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


async def _builtin_tool_defs(tmp_path: Path) -> dict[str, ToolDefinition]:
    settings = PySettings(workspace=tmp_path)
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    fs_tools = await FileSystem(tools=settings.filesystem_tools).get_toolset().get_tools(ctx)
    defs = {name: tool.tool_def for name, tool in fs_tools.items()}
    shell_tool = host_shell(settings).get_toolset().tools["shell"]
    defs["shell"] = ToolDefinition(
        name="shell",
        description=shell_tool.description,
        parameters_json_schema=shell_tool.function_schema.json_schema,
        return_schema={"type": "string"},
    )
    return defs


async def test_builtin_catalog_deduplication_preserves_structure_and_originals(tmp_path: Path):
    originals = await _builtin_tool_defs(tmp_path)
    guidance = {
        "read_file": ("1-indexed", "configured read limit", "image/PDF/video", "leading hex"),
        "write_file": ("new hash", "expected_hash"),
        "edit_file": (
            "ordered replacements",
            "prior replacements",
            "context lines",
            "all match",
            "expected_hash",
        ),
        "list_files": ("ignore files", "hidden", "glob"),
        "grep": ("ripgrep regex", "literal=True", "0-20", "file:line:text", "file-line-text"),
        "shell": ("270", "~16 KB", "background", "PID", "log path", "status file", "tail", "kill"),
    }
    for name, orig in originals.items():
        schema_before = deepcopy(orig.parameters_json_schema)
        slim = slim_tool_definition(orig)
        assert orig.parameters_json_schema == schema_before
        assert slim.parameters_json_schema is not orig.parameters_json_schema
        for prop in slim.parameters_json_schema["properties"].values():
            assert "description" not in prop
        for defn in slim.parameters_json_schema.get("$defs", {}).values():
            assert "description" not in defn
        assert slim.parameters_json_schema.get("required") == schema_before.get("required")
        assert slim.parameters_json_schema.get("additionalProperties") is False
        rendered = slim.render_signature("...", is_async=True)
        assert "Args:" not in rendered
        for cue in guidance[name]:
            assert cue in (slim.description or "")


async def test_builtin_catalog_falls_back_on_drift_and_skips_unknown_tools(tmp_path: Path):
    originals = await _builtin_tool_defs(tmp_path)
    edit_drifted_desc = replace(originals["edit_file"], description="Drifted edit description.")
    slim_edit_desc = slim_tool_definition(edit_drifted_desc)
    assert slim_edit_desc.description == "Drifted edit description."
    assert slim_edit_desc.parameters_json_schema == edit_drifted_desc.parameters_json_schema
    assert "Args:" in slim_edit_desc.render_signature("...", is_async=True)

    grep_drifted_schema = deepcopy(originals["grep"].parameters_json_schema)
    grep_drifted_schema["properties"]["context"]["description"] = "Lines of context (0 to 50)."
    grep_drifted = replace(originals["grep"], parameters_json_schema=grep_drifted_schema)
    slim_grep = slim_tool_definition(grep_drifted)
    assert slim_grep.description == plain_description(originals["grep"].description)
    assert slim_grep.parameters_json_schema == grep_drifted_schema
    assert "0 to 50" in slim_grep.render_signature("...", is_async=True)

    shell_drifted_schema = deepcopy(originals["shell"].parameters_json_schema)
    shell_drifted_schema["properties"]["env"] = {"type": "string", "description": "Extra env."}
    shell_drifted = replace(originals["shell"], parameters_json_schema=shell_drifted_schema)
    slim_shell = slim_tool_definition(shell_drifted)
    assert slim_shell.description == SHELL_DESCRIPTION
    assert slim_shell.parameters_json_schema == shell_drifted_schema
    assert "Extra env." in slim_shell.render_signature("...", is_async=True)

    custom_schema = {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "Plugin query help."}},
        "required": ["query"],
    }
    custom = ToolDefinition(
        name="plugin_lookup",
        description="Look up a plugin record.",
        parameters_json_schema=deepcopy(custom_schema),
    )
    slim_custom = slim_tool_definition(custom)
    assert slim_custom.description == "Look up a plugin record."
    assert slim_custom.parameters_json_schema == custom_schema
    assert "Plugin query help." in slim_custom.render_signature("...", is_async=True)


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
    ctx = RunContext(
        deps=None, model=TestModel(), usage=RunUsage(), run_id="r"
    ).with_capability_state()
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


def test_verification_may_redirect_tracks_normal_states():
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage()).with_capability_state()
    cap = RequireVerification(max_attempts=2)
    ledger = cap._ledger(ctx)
    assert not verification_may_redirect(cap, ctx, wrapped_up=False)
    ledger.edits = 1
    assert verification_may_redirect(cap, ctx, wrapped_up=False)
    assert not verification_may_redirect(cap, ctx, wrapped_up=True)
    ledger.results = {"pytest": True}
    assert not verification_may_redirect(cap, ctx, wrapped_up=False)
    ledger.results = {"pytest": False}
    assert verification_may_redirect(cap, ctx, wrapped_up=False)
    ledger.results = {}
    ledger.attempts = 1
    ledger.calls = 2
    ledger.calls_at_redirect = 2
    assert not verification_may_redirect(cap, ctx, wrapped_up=False)
    ledger.calls = 3
    assert verification_may_redirect(cap, ctx, wrapped_up=False)
    ledger.attempts = 2
    assert not verification_may_redirect(cap, ctx, wrapped_up=False)
    zero = RequireVerification(max_attempts=0)
    zero._ledger(ctx).edits = 1
    assert not verification_may_redirect(zero, ctx, wrapped_up=False)


@pytest.mark.parametrize(
    ("attr", "bad_value"),
    [
        ("edits", None),
        ("edits", True),
        ("results", ["pytest"]),
        ("results", {"pytest": 1}),
        ("attempts", "1"),
        ("calls", None),
        ("calls_at_redirect", False),
    ],
)
def test_verification_may_redirect_falls_back_conservatively_on_drift(attr, bad_value):
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage()).with_capability_state()
    cap = RequireVerification(max_attempts=1)
    setattr(cap._ledger(ctx), attr, bad_value)
    assert verification_may_redirect(cap, ctx, wrapped_up=True)


def test_verification_may_redirect_missing_context_or_state():
    cap = RequireVerification(max_attempts=1)
    assert verification_may_redirect(cap, None, wrapped_up=True)
    bare_ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    assert verification_may_redirect(cap, bare_ctx, wrapped_up=True)


def test_find_bundled_claude_cli_handles_missing_and_error_specs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(_name: str) -> object:
        raise ValueError

    monkeypatch.setattr("py_agent._shims.claude_agent_sdk.cli.find_spec", _boom)
    assert find_bundled_claude_cli() is None

    monkeypatch.setattr("py_agent._shims.claude_agent_sdk.cli.find_spec", lambda _name: None)
    assert find_bundled_claude_cli() is None

    monkeypatch.setattr(
        "py_agent._shims.claude_agent_sdk.cli.find_spec",
        lambda _name: SimpleNamespace(submodule_search_locations=[str(tmp_path)]),
    )
    assert find_bundled_claude_cli() is None

    bundled = tmp_path / "_bundled" / "claude"
    bundled.parent.mkdir(parents=True)
    bundled.write_text("#!/bin/sh\n", encoding="utf-8")
    bundled.chmod(0o644)
    assert find_bundled_claude_cli() is None
    bundled.chmod(0o755)
    assert find_bundled_claude_cli() == bundled


def test_lookup_context_window_returns_none_when_snapshot_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail() -> object:
        raise RuntimeError

    monkeypatch.setattr("py_agent._shims.pydantic_ai_slim.private.get_snapshot", _fail)
    assert lookup_context_window("anthropic", "claude-opus-5-6") is None


def test_anthropic_5_6_provider_bindings_resolution_and_context_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeAnthropicModel(Model):
        def __init__(
            self,
            model_name: str,
            *,
            profile: ModelProfile | None = None,
            settings: ModelSettings | None = None,
        ) -> None:
            self._model_name = model_name
            super().__init__(settings=settings, profile=profile)

        @property
        def model_name(self) -> str:
            return self._model_name

        @property
        def system(self) -> str:
            return "anthropic"

        def _provider_model_profile(self) -> ModelProfile:
            return upstream_anthropic_model_profile(self._model_name) or {}

        async def request(self, messages, model_settings, model_request_parameters):
            raise NotImplementedError

    bindings = ProviderBindings(PySettings(), PluginRegistry([]))
    monkeypatch.setitem(sys.modules, "pydantic_ai.models.anthropic", None)
    assert bindings.resolve("anthropic:claude-opus-5-6") == "anthropic:claude-opus-5-6"

    monkeypatch.setitem(
        sys.modules,
        "pydantic_ai.models.anthropic",
        SimpleNamespace(AnthropicModel=_FakeAnthropicModel),
    )
    assert bindings.resolve("anthropic:claude-opus-5-5") == "anthropic:claude-opus-5-5"
    for unrelated in ("claude-opus-5-60", "claude-sonnet-5-6foo"):
        assert anthropic_5_6_profile_override(unrelated) is None
        assert fallback_pricing_model("anthropic", unrelated) is None
        assert lookup_context_window("anthropic", unrelated) is None
        assert bindings.resolve(f"anthropic:{unrelated}") == f"anthropic:{unrelated}"

    reporter = ReportContextUsage()
    history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content="hello")])]
    for spec in (
        "anthropic:claude-opus-5-6",
        "anthropic:claude-sonnet-5-6",
        "anthropic:claude-opus-5-6-20261201",
        "anthropic:claude-sonnet-5-6-20261201",
    ):
        resolved = bindings.resolve(spec)
        assert isinstance(resolved, _FakeAnthropicModel)
        profile = dict(resolved.profile)
        assert profile["thinking_always_enabled"] is True
        assert profile["supports_forced_tool_choice"] is False
        assert profile["anthropic_binds_thinking_blocks"] is True
        assert profile["anthropic_disallows_top_effort_when_thinking_disabled"] is False
        assert profile["anthropic_supports_fast_speed"] is False
        if "sonnet-5-6" in spec:
            assert profile["anthropic_disables_thinking_with_between_tools"] is False
            assert profile["needs_sealed_system_blocks"] is False
            assert profile["supports_inline_system_prompts"] is True
            assert profile["supports_request_scoped_system_prompts"] is True
            assert profile["supports_mid_conversation_effort"] is True
            assert profile["tool_addition_mode"] == "by_reference"
        assert resolved.context_window == 1_000_000
        assert resolve_context_window(resolved) == 1_000_000
        assert bindings.profile_context_window(spec) == 1_000_000
        reading = reporter._reading(history, resolved, None)
        assert reading.window_tokens == 1_000_000
        assert reading.resolved is True

    def _missing_key(*_args: object, **_kwargs: object) -> object:
        msg = "ANTHROPIC_API_KEY missing"
        raise UserError(msg)

    monkeypatch.setitem(
        sys.modules,
        "pydantic_ai.models.anthropic",
        SimpleNamespace(AnthropicModel=_missing_key),
    )
    assert bindings.resolve("anthropic:claude-opus-5-6") == "anthropic:claude-opus-5-6"
