"""Real tmux PTY live verification for interactive TUI diff review notes."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from verification.live.env import (
    BuiltWheelEnv,
    LoopbackServerInfo,
    loopback_server,
    send_tmux_line,
    sha256_file,
    tmux_py_session,
    wait_for_pane_text,
    wait_for_tmux_exit,
)

UNUSUAL_PATH = "a [review] `demo` b/file.txt"
_CLIENT_MARKERS = (
    "client-branch",
    "CLIENT_ONLY_MARKER_55",
    "CLIENT_DIRTY_DIFF_MARKER",
    "CLIENT_REAL_WRONG_66",
    "CLIENT_TRAP_WRONG_44",
)
_UNUSUAL_COMMITTED = 'alpha_keep\nold_ref = "@trap.txt"\nmiddle_line\nold_tail\n' + "".join(
    f"keep_{i:02d}\n" for i in range(1, 11)
)
_UNUSUAL_EDITED = 'alpha_keep\nnew_ref = "safe_value"\nmiddle_line\nnew_tail_added\n' + "".join(
    f"keep_{i:02d}\n" for i in range(1, 11)
)
_NOTES_COMMITTED = (
    "s1_a\ns1_b\ns1_old\ns1_c\ns1_d\n"
    "pad_1\npad_2\npad_3\npad_4\npad_5\npad_6\npad_7\n"
    "s2_a\ns2_b\ns2_old\ns2_c\ns2_d\n"
    "pad_8\npad_9\npad_10\npad_11\npad_12\npad_13\npad_14\n"
    "s2_a\ns2_b\ns2_old\ns2_c\ns2_d\n"
)


def _git(repo: Path, *args: str) -> None:
    executable = shutil.which("git")
    if executable is None:
        msg = "git is required for tui_pty_diff_review"
        raise RuntimeError(msg)
    subprocess.run([executable, *args], cwd=repo, check=True, capture_output=True, text=True)


def _init_repo(repo: Path, branch: str, files: dict[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", branch)
    for rel, content in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=Live", "-c", "user.email=live@example.org", "commit", "-m", "init")


def _notes_content(*, first_line: str, duplicate_second: bool) -> str:
    content = _NOTES_COMMITTED.replace("s1_old", first_line, 1)
    return content.replace("s2_old", "s2_dup_cand", 2 if duplicate_second else 1)


def _setup_repos(srv_ws: Path, client_ws: Path) -> None:
    _init_repo(
        srv_ws,
        "srv-branch",
        {
            UNUSUAL_PATH: _UNUSUAL_COMMITTED,
            "notes.txt": _NOTES_COMMITTED,
            "trap.txt": "TRAP_SECRET_77\n",
            "real.txt": "REAL_ATTACH_88\n",
        },
    )
    (srv_ws / UNUSUAL_PATH).write_text(_UNUSUAL_EDITED, encoding="utf-8")
    (srv_ws / "notes.txt").write_text(
        _notes_content(first_line="server_edit_marker", duplicate_second=False), encoding="utf-8"
    )
    _init_repo(
        client_ws,
        "client-branch",
        {
            "client_only.txt": "CLIENT_ONLY_MARKER_55\n",
            "real.txt": "CLIENT_REAL_WRONG_66\n",
            "trap.txt": "CLIENT_TRAP_WRONG_44\n",
        },
    )
    (client_ws / "client_only.txt").write_text("CLIENT_DIRTY_DIFF_MARKER\n", encoding="utf-8")


def _press(session: str, *keys: str) -> None:
    for key in keys:
        subprocess.run(["tmux", "send-keys", "-t", session, key], check=True)
        time.sleep(0.08)


def _type(session: str, text: str) -> None:
    subprocess.run(["tmux", "send-keys", "-t", session, "-l", text], check=True)


def _open_palette_item(session: str, label: str) -> None:
    _press(session, "F1")
    wait_for_pane_text(session, label)
    _type(session, label)
    wait_for_pane_text(session, label, absent=("Switch model",))
    time.sleep(0.12)
    _press(session, "Enter")


def _add_note(session: str, text: str, count: int) -> str:
    _press(session, "Enter")
    wait_for_pane_text(session, "Editing note")
    _type(session, text)
    wait_for_pane_text(session, text)
    _press(session, "Enter")
    return wait_for_pane_text(session, "Saved review note.", f"{count} notes")


def _assert_no_client_leaks(text: str) -> None:
    for marker in _CLIENT_MARKERS:
        assert marker not in text, f"Client marker {marker!r} leaked into: {text}"


def _read_requests(srv: LoopbackServerInfo) -> list[dict[str, Any]]:
    path = srv.db_path.parent / "diff_requests.json"
    if not path.exists():
        return []
    return list(json.loads(path.read_text(encoding="utf-8")))


def _check_captured_snapshot(session: str, srv_ws: Path, captures: list[str]) -> None:
    send_tmux_line(session, "/diff")
    card = wait_for_pane_text(session, "Unstaged changes", "F1 review", "notes.txt")
    _assert_no_client_leaks(card)
    captures.append("=== /diff CARD ===\n" + card)

    notes_path = srv_ws / "notes.txt"
    notes_path.write_text(
        _notes_content(first_line="mutated_after_capture", duplicate_second=False),
        encoding="utf-8",
    )
    _open_palette_item(session, "Review captured diff")
    captured = wait_for_pane_text(session, "Diff Review (Unstaged)")
    _press(session, "f")
    captured_notes = wait_for_pane_text(
        session, "server_edit_marker", absent=("mutated_after_capture",)
    )
    _assert_no_client_leaks(captured_notes)
    captures.append("=== CAPTURED SNAPSHOT STABLE ===\n" + captured_notes)

    _press(session, "r")
    refreshed = wait_for_pane_text(session, "Refreshed diff.", "mutated_after_capture")
    captures.append("=== CAPTURED REFRESHED ===\n" + refreshed)
    _press(session, "Escape")
    wait_for_pane_text(session, "idle", absent=("Diff Review",))
    notes_path.write_text(
        _notes_content(first_line="server_edit_marker", duplicate_second=False),
        encoding="utf-8",
    )
    assert "Diff Review (Unstaged)" in captured, captured


def _check_draft_selection_and_submit(
    session: str, srv: LoopbackServerInfo, captures: list[str]
) -> dict[str, Any]:
    _type(session, "Draft @real.txt KEEP_TAIL")
    wait_for_pane_text(session, "Draft @real.txt KEEP_TAIL")
    _press(session, "S-Left", "S-Left", "S-Left", "S-Left")

    _open_palette_item(session, "Review unstaged diff")
    wait_for_pane_text(session, "Diff Review (Unstaged)")
    _press(session, *(["Down"] * 7))
    wait_for_pane_text(session, "· +new_tail_added")
    _add_note(session, "check added tail", 1)
    _press(session, *(["Up"] * 4))
    wait_for_pane_text(session, '· -old_ref = "@trap.txt"')
    noted = _add_note(session, "check removed trap", 2)
    captures.append("=== ANNOTATED TWO LINES ===\n" + noted)

    assert _read_requests(srv) == [], _read_requests(srv)
    _press(session, "Escape")
    inserted = wait_for_pane_text(session, "Review · unstaged", absent=("Diff Review",))
    assert _read_requests(srv) == [], _read_requests(srv)

    _type(session, "SELOK")
    replaced = wait_for_pane_text(session, "Draft @real.txt KEEP_SELOK", absent=("KEEP_TAIL",))
    captures.append("=== SELECTION PRESERVED ===\n" + replaced)

    _press(session, "Enter")
    submitted = wait_for_pane_text(session, "ECHO_OK:", "idle")
    captures.append("=== FIRST SUBMIT ===\n" + submitted)

    reqs = _read_requests(srv)
    assert len(reqs) == 1, reqs
    prompt = "\n".join(reqs[0]["inputs"])
    expected_old = "Review · unstaged · ``a [review] `demo` b/file.txt`` · old line 2 (removed)"
    expected_new = "Review · unstaged · ``a [review] `demo` b/file.txt`` · new line 4"
    for fragment in (
        "Draft @real.txt KEEP_SELOK",
        expected_old,
        '│ -old_ref = "@trap.txt"',
        "Note: check removed trap",
        expected_new,
        "│ +new_tail_added",
        "Note: check added tail",
        "REAL_ATTACH_88",
    ):
        assert fragment in prompt, prompt
    assert prompt.index(expected_old) < prompt.index(expected_new), prompt
    assert "KEEP_TAIL" not in prompt, prompt
    assert "TRAP_SECRET_77" not in prompt, prompt
    assert reqs[0]["attachments"] == ["real.txt"], reqs[0]
    _assert_no_client_leaks(prompt)
    return {
        "zero_prompts_before_submit": True,
        "selection_preserved": True,
        "ordered_old_before_new": True,
        "attachments": reqs[0]["attachments"],
        "inserted_preview_seen": "Review · unstaged" in inserted,
    }


def _check_active_held_turn(
    session: str, srv: LoopbackServerInfo, captures: list[str]
) -> dict[str, Any]:
    release_file = srv.db_path.parent / "release_hold"
    release_file.unlink(missing_ok=True)
    send_tmux_line(session, "HOLD_DIFF_TURN")
    wait_for_pane_text(session, "HOLDING_DIFF_TURN...")

    send_tmux_line(session, "/diff review")
    wait_for_pane_text(session, "Diff Review (Unstaged)")
    _press(session, *(["Down"] * 4))
    wait_for_pane_text(session, '· +new_ref = "safe_value"')
    _add_note(session, "steer with @real.txt", 1)
    _press(session, "Escape")
    held = wait_for_pane_text(
        session,
        "Note: steer with @real.txt",
        "HOLDING_DIFF_TURN...",
        absent=("Diff Review", "idle"),
    )
    captures.append("=== HELD TURN NOTE INSERTED ===\n" + held)

    _press(session, "Enter")
    wait_for_pane_text(session, "Steering ·")
    _type(session, "FOLLOWUP_AFTER_DIFF")
    wait_for_pane_text(session, "FOLLOWUP_AFTER_DIFF")
    _press(session, "M-Enter")
    queued = wait_for_pane_text(session, "Queued #1: FOLLOWUP_AFTER_DIFF", "Steering ·")
    captures.append("=== STEER AND FOLLOWUP QUEUED ===\n" + queued)

    release_file.write_text("go\n", encoding="utf-8")
    finished = wait_for_pane_text(
        session, "HOLD_RELEASED", "DIFF_STEER_OK", "DIFF_FOLLOWUP_OK", "idle"
    )
    captures.append("=== HELD TURN COMPLETED ===\n" + finished)

    reqs = _read_requests(srv)
    assert len(reqs) == 4, reqs
    hold_run, steer_req, followup_req = reqs[1]["run"], reqs[2], reqs[3]
    steer_text = "\n".join(steer_req["inputs"])
    assert steer_req["run"] == hold_run, reqs
    assert followup_req["run"] != hold_run, reqs
    assert "Note: steer with @real.txt" in steer_text, steer_text
    assert '│ +new_ref = "safe_value"' in steer_text, steer_text
    assert "REAL_ATTACH_88" in steer_text, steer_text
    assert "TRAP_SECRET_77" not in steer_text, steer_text
    assert steer_req["attachments"] == ["real.txt"], steer_req
    _assert_no_client_leaks(steer_text)
    return {
        "steer_same_run": True,
        "followup_new_run": True,
        "steer_attachments": steer_req["attachments"],
    }


def _check_refresh_and_truncation(
    session: str, srv_ws: Path, captures: list[str]
) -> dict[str, Any]:
    send_tmux_line(session, "/diff review")
    wait_for_pane_text(session, "Diff Review (Unstaged)")
    _press(session, "f")
    wait_for_pane_text(session, "File: notes.txt")
    _press(session, "n", "Down", "Down", "Down", "Down")
    wait_for_pane_text(session, "notes.txt · +server_edit_marker")
    _add_note(session, "will go stale", 1)
    _press(session, "n", "Down", "Down", "Down", "Down", "Down")
    wait_for_pane_text(session, "notes.txt · +s2_dup_cand")
    _add_note(session, "will go ambiguous", 2)

    (srv_ws / "notes.txt").write_text(
        _notes_content(first_line="s1_old", duplicate_second=True), encoding="utf-8"
    )
    _press(session, "r")
    reconciled = wait_for_pane_text(session, "Refreshed diff (1 ambiguous, 1 stale).")
    captures.append("=== REFRESH STALE AND AMBIGUOUS ===\n" + reconciled)
    _press(session, "Tab")
    notes_view = wait_for_pane_text(session, "Saved Notes", "[ambiguous]", "[stale]")
    captures.append("=== SAVED NOTES VIEW ===\n" + notes_view)
    _press(session, "Tab")
    wait_for_pane_text(session, "Patch")

    huge_tail = "".join(f"huge_payload_{i:04d}_" + "x" * 70 + "\n" for i in range(1800))
    (srv_ws / UNUSUAL_PATH).write_text(_UNUSUAL_EDITED + huge_tail, encoding="utf-8")
    _press(session, "r")
    truncated = wait_for_pane_text(session, "· truncated", "Refreshed diff (2 unavailable).")
    captures.append("=== REFRESH TRUNCATED ===\n" + truncated)

    _press(session, "b", "n")
    _press(session, "Enter")
    wait_for_pane_text(session, "Editing note")
    _press(session, "Escape")
    wait_for_pane_text(session, "Edit cancelled.")

    _press(session, "n")
    wait_for_pane_text(session, "[incomplete]")
    _press(session, "Enter")
    blocked = wait_for_pane_text(session, "Incomplete truncated hunk cannot be annotated.")
    captures.append("=== INCOMPLETE HUNK BLOCKED ===\n" + blocked)

    _press(session, "d")
    wait_for_pane_text(session, "Discard all notes?")
    _press(session, "Enter")
    wait_for_pane_text(session, "idle", absent=("Diff Review",))
    return {
        "stale_and_ambiguous_verified": True,
        "truncated_unavailable_verified": True,
        "incomplete_hunk_blocked": True,
        "complete_hunk_editable_when_truncated": True,
    }


def _check_compact_60x18(session: str, captures: list[str]) -> None:
    subprocess.run(
        ["tmux", "resize-window", "-t", session, "-x", "60", "-y", "18"],
        check=True,
        capture_output=True,
    )
    time.sleep(0.25)
    send_tmux_line(session, "/diff review")
    compact = wait_for_pane_text(session, "Diff Review", "truncated")
    captures.append("=== COMPACT 60x18 ===\n" + compact)
    _press(session, "Escape")
    wait_for_pane_text(session, "idle", absent=("Diff Review",))
    subprocess.run(
        ["tmux", "resize-window", "-t", session, "-x", "120", "-y", "40"],
        check=True,
        capture_output=True,
    )
    time.sleep(0.2)


def _check_resume_replay(env: BuiltWheelEnv, client_ws: Path, captures: list[str]) -> None:
    with (
        loopback_server(env, "diff-review", enable_git=True) as restarted,
        tmux_py_session(
            env,
            "diff-review-replay",
            ["--connect", restarted.url, "-w", str(client_ws), "--resume", "diff-review"],
        ) as session,
    ):
        replay = wait_for_pane_text(
            session,
            "DIFF_FOLLOWUP_OK",
            "Draft @real.txt KEEP_SELOK",
            "Note: check removed trap",
            "Note: check added tail",
        )
        assert "Note: check added tail" in replay, replay
        for hidden in ("<referenced_file", "REAL_ATTACH_88", "TRAP_SECRET_77", "TUI client"):
            assert hidden not in replay, replay
        _assert_no_client_leaks(replay)
        captures.append("=== RESUME REPLAY ===\n" + replay)
        send_tmux_line(session, "/quit")
        wait_for_tmux_exit(session)


def run_tmux_diff_review(env: BuiltWheelEnv, artifact_dir: Path) -> dict[str, Any]:
    """Drive full interactive diff review workflow over --connect inside real tmux PTY."""
    srv_ws = env.tmp_dir / "srv-diff-review" / "workspace"
    client_ws = env.tmp_dir / "tmux-diff-client"
    _setup_repos(srv_ws, client_ws)
    captures: list[str] = []

    with (
        loopback_server(env, "diff-review", enable_git=True) as srv,
        tmux_py_session(
            env,
            "diff-review",
            ["--connect", srv.url, "-w", str(client_ws), "-s", "diff-review"],
        ) as session,
    ):
        boot = wait_for_pane_text(session, "esc interrupt", "(srv-branch)")
        _assert_no_client_leaks(boot)
        captures.append("=== BOOT ===\n" + boot)
        _check_captured_snapshot(session, srv.workspace, captures)
        submit_proof = _check_draft_selection_and_submit(session, srv, captures)
        held_proof = _check_active_held_turn(session, srv, captures)
        refresh_proof = _check_refresh_and_truncation(session, srv.workspace, captures)
        _check_compact_60x18(session, captures)
        send_tmux_line(session, "/quit")
        wait_for_tmux_exit(session)

    _check_resume_replay(env, client_ws, captures)
    capture_path = artifact_dir / "tmux_diff_review.txt"
    capture_path.write_text("\n\n".join(captures) + "\n", encoding="utf-8")
    return {
        "passed": True,
        "capture_file": capture_path.name,
        "capture_sha256": sha256_file(capture_path),
        "session_cleaned": True,
        "submit": submit_proof,
        "held_turn": held_proof,
        "refresh": refresh_proof,
        "compact_60x18": True,
        "resume_replay_clean": True,
    }
