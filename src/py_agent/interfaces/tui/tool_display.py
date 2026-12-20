"""Display-only cleanup of tool results: hide framework plumbing, humanise answers."""

import json
import re

from py_agent.interfaces.tui.indicators import parse_json_mapping

TOOL_OUTCOME_KEY = "py.tool_outcome"
ERROR_OUTCOMES = frozenset({"failed", "retried"})
QUESTION_TOOLS = frozenset({"ask_user_question"})
_PHASE_NAMES = {"run_code": "Running code", "shell": "Running shell"}
_FRAMEWORK_TAGS = re.compile(
    r"<(plan_reminder|system-reminder)>.*?</\1>\s*", flags=re.DOTALL | re.IGNORECASE
)
_EXCESS_BLANKS = re.compile(r"\n{3,}")


def tool_phase_label(name: str) -> str:
    """Name the working phase after what the tool does, not its internal identifier."""
    return _PHASE_NAMES.get(name, f"Running {name}")


def _is_supervisor_line(stripped: str) -> bool:
    if stripped.startswith("PID:") and "(supervisor;" in stripped:
        return True
    if stripped.startswith(("Output:", "Status:")) and ".pydantic-ai-harness/" in stripped:
        return True
    return stripped.startswith("{") and '"exit_code"' in stripped and '"pid"' in stripped


def strip_framework_text(text: str) -> str:
    """Drop plan reminders and shell supervisor bookkeeping that only the model needs."""
    without_tags = _FRAMEWORK_TAGS.sub("", text)
    kept = [line for line in without_tags.splitlines() if not _is_supervisor_line(line.strip())]
    return _EXCESS_BLANKS.sub("\n\n", "\n".join(kept)).strip()


def _answer_text(value: object) -> str:
    if isinstance(value, list):
        return ", ".join(_answer_text(item) for item in value) or "(no answer)"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def format_question_answers(text: str) -> str:
    """Render `{"question header": ["choice"]}` replies as readable `header → choice` lines."""
    parsed = parse_json_mapping(text)
    if len(parsed) == 0:
        return text
    return "\n".join(f"{header} → {_answer_text(value)}" for header, value in parsed.items())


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
    "format_question_answers",
    "strip_framework_text",
    "tool_phase_label",
]
