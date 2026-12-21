"""SHIM(pydantic-ai-harness): Read the handles out of the Shell tool's plain-text result.

`shell` returns one string: the command's output tail, then a `PID: <n> (supervisor; ...)` line,
`Output:` and `Status:` lines naming the job's log and status files, and the status JSON. Only
the exit code is also given as metadata. The harness has no option to leave the handles out for a
finished command and no structured form of them, so the model-facing copy and the transcript
both find them by their text.

Remove when: review-by: 2027-06-01
"""

import json
import re

_TRUNCATED = "[... output truncated"
_HANDLES = re.compile(
    r"PID: (\d+) \(supervisor; [^\n]*\)\nOutput: [^\n]*\nStatus: [^\n]*\n"
    r"(\{\"pid\": \1, \"exit_code\": -?\d+\})\Z"
)
_STATUS_END = re.compile(r'"exit_code":\s*(-?\d+)\s*}\s*$')
_SUPERVISOR = re.compile(r"PID: \d+ \(supervisor;")
_JOB_FILE = re.compile(
    r"(?:Output|Status): \S.*/shell/[^/\s]+/(?:output\.log|stdout\.log|status\.json)"
)


def is_complete_result(metadata: object) -> bool:
    """Read the exit and truncation fields used by Shell in ToolReturn metadata."""
    return (
        isinstance(metadata, dict)
        and isinstance(metadata.get("exit_code"), int)
        and not metadata.get("truncated")
    )


def compact_shell_text(text: str) -> str:
    """Keep a finished command's output and status line, without its log and status file paths."""
    if text.startswith(_TRUNCATED):
        return text
    return _HANDLES.sub(r"\2", text, count=1)


def is_shell_handle_line(stripped: str) -> bool:
    """Report whether a stripped line is one of a shell job's PID, log or status handles."""
    return (
        _SUPERVISOR.match(stripped) is not None
        or _JOB_FILE.fullmatch(stripped) is not None
        or (stripped.startswith("{") and '"exit_code"' in stripped and '"pid"' in stripped)
    )


def _exit_code(stripped: str) -> int | None:
    try:
        status = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    code = status.get("exit_code") if isinstance(status, dict) else None
    return code if isinstance(code, int) and not isinstance(code, bool) else None


def split_shell_result(raw: str) -> tuple[str, int | None]:
    """Return a shell result's output without its handles, and the exit code its status gives."""
    kept: list[str] = []
    exit_code: int | None = None
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("{") and '"exit_code"' in stripped:
            code = _exit_code(stripped)
            if code is not None:
                exit_code = code
                continue
        if _SUPERVISOR.match(stripped) is None and _JOB_FILE.fullmatch(stripped) is None:
            kept.append(line)
    return "\n".join(kept).rstrip().lstrip("\n"), exit_code


def final_exit_code(text: str) -> int | None:
    """Return the exit code of the status JSON a shell result ends with, if it has one."""
    match = _STATUS_END.search(text)
    return int(match[1]) if match is not None else None
