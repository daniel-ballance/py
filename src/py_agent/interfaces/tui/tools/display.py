"""Display-only cleanup of tool results: hide framework plumbing, humanise answers."""

import json
import re
from collections.abc import Mapping

from py_agent._shims.pydantic_ai_harness.file_text import drop_content_hash, read_banner_path
from py_agent._shims.pydantic_ai_harness.shell_text import is_shell_handle_line
from py_agent._shims.pydantic_ai_slim.model_http_error_text import parse_model_http_error
from py_agent.interfaces.tui.chrome.indicators import parse_json_mapping, unwrap_code_mode_output
from py_agent.interfaces.tui.keys.hotkeys import shortcut
from py_agent.protocol import RECOVERY_METADATA_KEY

TOOL_OUTCOME_KEY = "py.tool_outcome"
ERROR_OUTCOMES = frozenset({"failed", "retried"})
QUESTION_TOOLS = frozenset({"ask_user_question"})
_PHASE_NAMES = {"run_code": "Running code", "shell": "Running shell"}
_FRAMEWORK_TAGS = re.compile(
    r"<(plan_reminder|system-reminder)>.*?</\1>\s*", flags=re.DOTALL | re.IGNORECASE
)
_EXCESS_BLANKS = re.compile(r"\n{3,}")
_DECLINED_PREFIX = "The user declined to answer."
_MODEL_CODES = frozenset({"model_not_found", "model_not_supported"})
_ACTIVITY_CALL = re.compile(r"^(?P<name>[a-z_]+)\((?P<arg>.*)\)$", flags=re.DOTALL)
_ACTIVITY_VERBS = {
    "read_file": "read",
    "edit_file": "edit",
    "write_file": "write",
    "list_files": "list",
    "grep": "grep",
}


def tool_phase_label(name: str) -> str:
    """Name the working phase after what the tool does, not its internal identifier."""
    return _PHASE_NAMES.get(name, f"Running {name}")


def humanize_activity(summary: str) -> str:
    """Show a nested call as `read src/app.py` or `$ make test`, like a direct tool header."""
    match = _ACTIVITY_CALL.match(summary)
    if match is None:
        return summary
    name, arg = match["name"], match["arg"]
    if name == "shell" and arg:
        return f"$ {arg}"
    verb = _ACTIVITY_VERBS.get(name)
    if verb is None or not arg:
        return summary
    return f"{verb} {arg}"


def run_error_text(message: str) -> str:
    """Format a failed run for the transcript, humanising provider HTTP errors."""
    return f"Error: {humanize_run_error(message)}"


def humanize_run_error(message: str) -> str:
    """Lead provider HTTP errors with their own message instead of a raw response dict."""
    parsed = parse_model_http_error(message)
    if parsed is None:
        return message
    status, body = parsed
    error = body.get("error", body) if isinstance(body, dict) else None
    text = error.get("message") if isinstance(error, dict) else None
    if not isinstance(text, str) or not text.strip():
        return message
    code = error.get("code") if isinstance(error, dict) else None
    detail = f"{status} {code}" if isinstance(code, str) else status
    hint = (
        f" · {shortcut('app.model.select').lower()} to pick another model"
        if code in _MODEL_CODES
        else ""
    )
    return f"{text.strip()} ({detail}){hint}"


def strip_framework_text(text: str) -> str:
    """Drop model-only text: plan reminders, shell supervisor lines and content hashes.

    Only blank lines are trimmed at the ends, so a read result keeps its gutter indent.
    """
    without_tags = _FRAMEWORK_TAGS.sub("", text)
    kept = [
        drop_content_hash(line)
        for line in without_tags.splitlines()
        if not is_shell_handle_line(line.strip()) and read_banner_path(line.strip()) is None
    ]
    return _EXCESS_BLANKS.sub("\n\n", "\n".join(kept)).rstrip().lstrip("\n")


def _answer_text(value: object) -> str:
    if isinstance(value, list):
        return ", ".join(_answer_text(item) for item in value) or "(no answer)"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def is_declined_answer(text: str) -> bool:
    """Report whether the harness told the model the user declined the question."""
    return text.strip().startswith(_DECLINED_PREFIX)


def format_question_answers(text: str) -> str:
    """Render `{"question header": ["choice"]}` replies as readable `header → choice` lines."""
    if is_declined_answer(text):
        return "Declined"
    parsed = parse_json_mapping(text)
    if len(parsed) == 0:
        return text
    return "\n".join(f"{header} → {_answer_text(value)}" for header, value in parsed.items())


def _label_read_banner(text: str) -> str:
    """Keep a read result's path as its first line, so joined files stay told apart."""
    first, _, rest = text.strip("\n").partition("\n")
    path = read_banner_path(first.strip())
    return f"{path}\n{rest}" if path is not None else text


def _text_list(value: object) -> str | None:
    if isinstance(value, list) and value and all(isinstance(item, str) for item in value):
        return "\n\n".join(_label_read_banner(item).rstrip() for item in value)
    return None


def code_mode_text(raw: str) -> str:
    """Show CodeMode results as text, with a returned list of tool results as labelled blocks."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return unwrap_code_mode_output(raw)
    joined = _text_list(parsed)
    if joined is not None:
        return joined
    envelope = isinstance(parsed, dict) and parsed and set(parsed) <= {"output", "result", "error"}
    joined = _text_list(parsed.get("result")) if envelope else None
    if joined is None:
        return unwrap_code_mode_output(raw)
    around = {
        key: unwrap_code_mode_output(json.dumps({key: value}))
        for key, value in parsed.items()
        if value is not None
    }
    parts = [around.get("output", ""), joined, around.get("error", "")]
    return "\n".join(part.rstrip().lstrip("\n") for part in parts if part.strip())


_RECOVERY_FOOTER_NOTES: dict[str, str] = {
    "completed_unavailable": "completed (output unavailable)",
    "unknown": "interrupted (outcome unknown)",
}


def is_unapplied_result(outcome: object, metadata: Mapping[str, object] | None) -> bool:
    """Return True when an interrupted or recovered tool must not render as applied."""
    return outcome == "interrupted" or (metadata is not None and RECOVERY_METADATA_KEY in metadata)


def recovery_footer_note(outcome: object, metadata: Mapping[str, object] | None) -> str | None:
    """Return the muted footer suffix for an interrupted or recovered tool card."""
    recovery = metadata.get(RECOVERY_METADATA_KEY) if metadata is not None else None
    if isinstance(recovery, str) and recovery in _RECOVERY_FOOTER_NOTES:
        return _RECOVERY_FOOTER_NOTES[recovery]
    return "interrupted" if outcome == "interrupted" else None


def tool_footer_label(tool_name: str, *, elapsed: str, declined: bool) -> str:
    """Return the non-error footer label for a completed tool invocation."""
    if tool_name in QUESTION_TOOLS:
        return "Declined" if declined else "Answered"
    return f"codemode · {elapsed}" if tool_name == "run_code" else f"Took {elapsed}"


def clean_tool_result(tool_name: str, text: str) -> str:
    """Return the result text a person should see for `tool_name`."""
    if tool_name in QUESTION_TOOLS:
        return format_question_answers(text)
    return strip_framework_text(text)


__all__ = [
    "ERROR_OUTCOMES",
    "QUESTION_TOOLS",
    "TOOL_OUTCOME_KEY",
    "clean_tool_result",
    "code_mode_text",
    "format_question_answers",
    "humanize_activity",
    "humanize_run_error",
    "is_declined_answer",
    "is_unapplied_result",
    "recovery_footer_note",
    "run_error_text",
    "strip_framework_text",
    "tool_footer_label",
    "tool_phase_label",
]
