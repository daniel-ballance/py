"""Live tmux PTY journeys for /queue editing, removal, @file refs, and delivery races."""

import json
import re
import subprocess
import time
from typing import Any

from verification.live.env import (
    capture_pane,
    send_tmux_line,
    wait_for_pane,
    wait_for_pane_text,
)

_EDITED_PROMPT = "/literal ATTACH_CHECK @alpha.txt"
_EDIT_TITLE = "Edit Queued Follow-up"
_EDIT_HINT = "leading / or ! stays literal text"


def _press(session: str, key: str) -> None:
    subprocess.run(["tmux", "send-keys", "-t", session, key], check=True)


def _type(session: str, text: str) -> None:
    subprocess.run(["tmux", "send-keys", "-t", session, "-l", text], check=True)


def _send(session: str, text: str, key: str) -> None:
    before = capture_pane(session).count(text)
    _type(session, text)
    wait_for_pane_text(session, text, occurrences=before + 1)
    _press(session, key)


def _editor_region(pane: str) -> str | None:
    start = pane.find(_EDIT_TITLE)
    end = pane.find(_EDIT_HINT)
    if start == -1 or end == -1 or end <= start:
        return None
    return pane[start + len(_EDIT_TITLE) : end]


def _wait_edit_open(session: str, prefilled: str) -> str:
    return wait_for_pane(
        session,
        lambda pane: (
            "Queued Follow-ups (" not in pane
            and (region := _editor_region(pane)) is not None
            and prefilled in region
        ),
        description=f"edit modal prefilled with {prefilled!r}",
    )


def _wait_edit_cleared(session: str, previous: str) -> str:
    return wait_for_pane(
        session,
        lambda pane: (region := _editor_region(pane)) is not None and previous not in region,
        description=f"edit modal cleared of {previous!r}",
    )


def _wait_edit_contains(session: str, expected: str) -> str:
    return wait_for_pane(
        session,
        lambda pane: (region := _editor_region(pane)) is not None and expected in region,
        description=f"edit modal containing {expected!r}",
    )


_ANSI_SGR_RE = re.compile(r"(?:\x1b\[[0-9;]*m)+")


def _line_with(pane: str, needle: str) -> str:
    return next((line for line in pane.splitlines() if needle in line), "")


def _row_style(pane: str, row_text: str) -> str | None:
    line = _line_with(pane, row_text)
    if not line:
        return None
    matches = _ANSI_SGR_RE.findall(line.split(row_text, 1)[0])
    return matches[-1] if matches else ""


def _move_down_to_row(session: str, from_row: str, to_row: str) -> None:
    before = capture_pane(session, escape_sequences=True)
    selected_style = _row_style(before, from_row)
    normal_style = _row_style(before, to_row)
    assert selected_style is not None, f"Expected row {from_row!r} in pane"
    assert normal_style is not None, f"Expected row {to_row!r} in pane"
    assert selected_style != normal_style, (
        f"Expected distinct highlight styles for {from_row!r} vs {to_row!r}: {selected_style!r}"
    )
    _press(session, "Down")
    wait_for_pane(
        session,
        lambda pane: (
            (new_to := _row_style(pane, to_row)) is not None
            and (new_from := _row_style(pane, from_row)) is not None
            and new_to == selected_style
            and new_from == normal_style
        ),
        escape_sequences=True,
        description=f"highlight moved from {from_row!r} to {to_row!r}",
    )


def _wait_requests(server: Any, expected_count: int, timeout: float = 15.0) -> list[dict[str, Any]]:
    path = server.db_path.parent / "requests.json"
    deadline = time.monotonic() + timeout
    last: list[dict[str, Any]] = []
    while time.monotonic() < deadline:
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                data = []
            if isinstance(data, list):
                last = data
                if len(data) >= expected_count:
                    return data
        time.sleep(0.05)
    msg = f"Timed out waiting for {expected_count} requests; got {len(last)}: {last}"
    raise AssertionError(msg)


def _journey_edit_remove_duplicate_attach(
    session: str, server: Any, captures: list[str]
) -> dict[str, Any]:
    gate = server.db_path.parent / "release_a"
    gate.unlink(missing_ok=True)
    send_tmux_line(session, "QUEUE_HOLD_A")
    wait_for_pane_text(session, "HOLDING_A")
    _send(session, "DUP_PROMPT", "M-Enter")
    wait_for_pane_text(session, "Queued #1: DUP_PROMPT")
    _send(session, "DUP_PROMPT", "M-Enter")
    wait_for_pane_text(session, "Queued #2: DUP_PROMPT")
    _send(session, "DROP_PROMPT", "M-Enter")
    wait_for_pane_text(session, "queued:3")

    send_tmux_line(session, "/queue")
    browse = wait_for_pane_text(
        session, "Queued Follow-ups (3)", "1. DUP_PROMPT", "2. DUP_PROMPT", "3. DROP_PROMPT"
    )
    captures.append("=== QUEUE MODAL BROWSE ===\n" + browse)

    _press(session, "Enter")
    _wait_edit_open(session, "DUP_PROMPT")
    _type(session, "_CANCELLED")
    _wait_edit_contains(session, "DUP_PROMPT_CANCELLED")
    _press(session, "Escape")
    wait_for_pane_text(
        session,
        "Queued Follow-ups (3)",
        "1. DUP_PROMPT",
        "2. DUP_PROMPT",
        absent=(_EDIT_TITLE, "DUP_PROMPT_CANCELLED"),
    )

    _move_down_to_row(session, "1. DUP_PROMPT", "2. DUP_PROMPT")
    _press(session, "Enter")
    _wait_edit_open(session, "DUP_PROMPT")
    _press(session, "C-u")
    _wait_edit_cleared(session, "DUP_PROMPT")
    _type(session, _EDITED_PROMPT)
    editing = _wait_edit_contains(session, _EDITED_PROMPT)
    assert f"DUP_PROMPT{_EDITED_PROMPT}" not in editing, editing
    _press(session, "Enter")
    updated = wait_for_pane_text(
        session, "Updated queued follow-up.", "1. DUP_PROMPT", f"2. {_EDITED_PROMPT}"
    )
    captures.append("=== QUEUE MODAL EDITED ===\n" + updated)

    _move_down_to_row(session, f"2. {_EDITED_PROMPT}", "3. DROP_PROMPT")
    _press(session, "d")
    wait_for_pane_text(
        session, "Removed queued follow-up.", "Queued Follow-ups (2)", absent=("DROP_PROMPT",)
    )
    _press(session, "Escape")
    wait_for_pane_text(session, "Queued #1: DUP_PROMPT", absent=("Queued Follow-ups (2)",))

    gate.write_text("go", encoding="utf-8")
    trace = _wait_requests(server, 3)
    delivered = wait_for_pane_text(
        session, "DUP_PROMPT_OK", "SEEN_ATTACHMENT: alpha.txt verified.", "idle ·"
    )
    captures.append("=== QUEUE EDITS DELIVERED ===\n" + delivered)

    assert len(trace) == 3, trace
    assert trace[0]["inputs"] == ["QUEUE_HOLD_A"], trace
    assert trace[1]["inputs"] == ["DUP_PROMPT"], trace
    attached = " ".join(str(part) for part in trace[2]["inputs"])
    assert _EDITED_PROMPT in attached, trace
    assert "MARKER_ALPHA_99" in attached, trace
    raw_trace = json.dumps(trace)
    assert "DROP_PROMPT" not in raw_trace, trace
    assert "DUP_PROMPT_CANCELLED" not in raw_trace, trace
    runs = list(dict.fromkeys(row["run"] for row in trace))
    assert len(runs) == 3, trace
    return {
        "requests": [row["inputs"] for row in trace],
        "attachment_verified": True,
        "dropped_absent": True,
        "cancel_preserved_original": True,
        "distinct_runs": len(runs),
    }


def _journey_delivery_race(session: str, server: Any, captures: list[str]) -> dict[str, Any]:
    gate = server.db_path.parent / "release_b"
    gate.unlink(missing_ok=True)
    send_tmux_line(session, "QUEUE_HOLD_B")
    wait_for_pane_text(session, "HOLDING_B")
    _send(session, "RACE_ORIG", "M-Enter")
    wait_for_pane_text(session, "Queued #1: RACE_ORIG")

    send_tmux_line(session, "/queue")
    wait_for_pane_text(session, "Queued Follow-ups (1)", "1. RACE_ORIG")
    _press(session, "Enter")
    _wait_edit_open(session, "RACE_ORIG")
    _type(session, "_REVISED")
    _wait_edit_contains(session, "RACE_ORIG_REVISED")

    gate.write_text("go", encoding="utf-8")
    warned = wait_for_pane_text(session, "Original follow-up was already sent.")
    captures.append("=== QUEUE DELIVERY RACE WARNING ===\n" + warned)

    _press(session, "Enter")
    stashed = wait_for_pane_text(
        session,
        "kept your revision in the composer",
        "RACE_ORIG_REVISED",
        "RACE_ORIG_OK",
        "idle ·",
        absent=("Edit Queued Follow-up",),
    )
    captures.append("=== QUEUE DELIVERY RACE STASHED ===\n" + stashed)

    trace = _wait_requests(server, 2)
    assert len(trace) == 2, trace
    assert trace[0]["inputs"] == ["QUEUE_HOLD_B"], trace
    assert trace[1]["inputs"] == ["RACE_ORIG"], trace
    assert "RACE_ORIG_REVISED" not in json.dumps(trace), trace

    _press(session, "C-c")
    wait_for_pane_text(session, "idle ·", absent=("RACE_ORIG_REVISED",))
    return {
        "requests": [row["inputs"] for row in trace],
        "stashed_to_composer": True,
        "duplicate_sent": False,
    }


def check_queue_edits(session: str, server: Any, captures: list[str]) -> dict[str, Any]:
    """Run live /queue edit/remove/duplicate/@file/cancel and delivery-race journeys."""
    return {
        "journey_a": _journey_edit_remove_duplicate_attach(session, server, captures),
        "journey_b": _journey_delivery_race(session, server, captures),
    }
