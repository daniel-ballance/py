"""Observe native tmux keys, both queues and the model's request boundaries."""

import json
import subprocess

from verification.live.env import (
    capture_pane,
    clean_env,
    loopback_server,
    send_tmux_line,
    tmux_py_session,
    wait_for_cursor_column,
    wait_for_pane_text,
    wait_for_tmux_exit,
)
from verification.live.queue_edits import check_queue_edits


def press(session, key):
    subprocess.run(["tmux", "send-keys", "-t", session, key], check=True)


_STEER_SHELL_MARKER = "$ until [ -f ../release_steer ]"


def send(session, text, key):
    before = capture_pane(session).count(text)
    subprocess.run(["tmux", "send-keys", "-t", session, "-l", text], check=True)
    wait_for_pane_text(session, text, occurrences=before + 1)
    press(session, key)


def assert_requests(server, expected, runs):
    trace = json.loads((server.db_path.parent / "requests.json").read_text())
    assert [row["inputs"] for row in trace] == expected, trace
    ids = [row["run"] for row in trace]
    assert all(ids), trace
    labels = list(dict.fromkeys(ids))
    assert [labels.index(key) for key in ids] == runs, trace
    first_followup = runs.index(1)
    previous = trace[first_followup]["preceding"]
    expected_reply = "SECOND_STEER_RECEIVED" if first_followup == 3 else "BOTH_STEERS_RECEIVED"
    assert previous == [expected_reply], trace
    return {"requests": [row["inputs"] for row in trace], "turns": runs, "after": previous[0]}


def check_queue(session, server, captures):
    gate = server.db_path.parent / "release_steer"
    gate.unlink(missing_ok=True)
    try:
        send_tmux_line(session, "STEER_TOOL")
        wait_for_pane_text(session, _STEER_SHELL_MARKER)
        send_tmux_line(session, "USE_NEW_PLAN")
        pending = wait_for_pane_text(session, "Steering · USE_NEW_PLAN", "Alt+Enter follow-up")
        assert "Alt+Enter follow-up" in pending, pending
        captures.append("=== PENDING STEER ===\n" + pending)
        send(session, "NEXT_ONE", "M-Enter")
        both = wait_for_pane_text(session, "Queued #1: NEXT_ONE", "Steering · USE_NEW_PLAN")
        assert "Steering · USE_NEW_PLAN" in both, both
        captures.append("=== STEERING AND ALT+ENTER ===\n" + both)
        send_tmux_line(session, "USE_DETAIL")
        wait_for_pane_text(session, "(+1 more)")
        send(session, "NEXT_TWO", "C-q")
        wait_for_pane_text(session, "(+2 more)")
    finally:
        gate.write_text("go", encoding="utf-8")
    delivered = wait_for_pane_text(
        session,
        "FOLLOW_UP_RECEIVED",
        "STEER_RECEIVED_BEFORE_FINISH",
        "SECOND_STEER_RECEIVED",
        "✓ shell · ",
        _STEER_SHELL_MARKER,
        "USE_NEW_PLAN",
        "idle ·",
        absent=("Steering ·",),
        occurrences=2,
    )
    assert "STEER_RECEIVED_BEFORE_FINISH" in delivered, delivered
    assert "SECOND_STEER_RECEIVED" in delivered, delivered
    assert delivered.count("FOLLOW_UP_RECEIVED") == 2, delivered
    assert delivered.count("USE_NEW_PLAN") == 1, delivered
    assert "✓ shell · " in delivered, delivered
    assert "Steering ·" not in delivered, delivered
    assert delivered.index(_STEER_SHELL_MARKER) < delivered.index("USE_NEW_PLAN"), delivered
    captures.append("=== STEER DELIVERED ===\n" + delivered)
    proof = assert_requests(
        server,
        [["STEER_TOOL"], ["USE_NEW_PLAN"], ["USE_DETAIL"], ["NEXT_ONE"], ["NEXT_TWO"]],
        [0, 0, 0, 1, 2],
    )
    proof["pending"] = ["Steering · USE_NEW_PLAN", "Queued #1: NEXT_ONE"]
    proof["edits"] = check_queue_edits(session, server, captures)
    send_tmux_line(session, "RESTORE_TOOL")
    wait_for_pane_text(session, "$ sleep 12")
    send_tmux_line(session, "RESTORE_MY_DRAFT")
    wait_for_pane_text(session, "Steering · RESTORE_MY_DRAFT")
    subprocess.run(["tmux", "send-keys", "-t", session, "Escape"], check=True)
    restored = wait_for_pane_text(
        session,
        "Restored 1 queued prompt",
        "RESTORE_MY_DRAFT",
        absent=("Steering ·",),
    )
    assert "Steering ·" not in restored, restored
    assert restored.count("RESTORE_MY_DRAFT") == 1, restored
    captures.append("=== ESC RESTORED THE DRAFT ===\n" + restored)
    subprocess.run(["tmux", "send-keys", "-t", session, "C-u"], check=True)
    wait_for_pane_text(session, "idle ·", absent=("RESTORE_MY_DRAFT",))
    return proof


def check_shortcuts(session, captures):
    press(session, "F6")
    model = wait_for_pane_text(session, "Select Model", "F11 use", "F12 close")
    assert "F11 use" in model, model
    assert "F12 close" in model, model
    captures.append("=== REMAPPED MODEL ===\n" + model)
    press(session, "F12")
    wait_for_pane_text(session, "F2 send", absent=("Select Model",))
    press(session, "F7")
    sessions = wait_for_pane_text(session, "Sessions · sort: recent", "F8 sort")
    assert "F8 sort" in sessions, sessions
    press(session, "F8")
    captures.append(
        "=== REMAPPED SORT ===\n" + wait_for_pane_text(session, "Sessions · sort: runs")
    )
    press(session, "F12")
    wait_for_pane_text(session, "F2 send", absent=("Sessions · sort:",))
    press(session, "F10")
    tools = wait_for_pane_text(session, "f10 collapse")
    captures.append("=== REMAPPED TOOLS ===\n" + tools)
    subprocess.run(["tmux", "send-keys", "-t", session, "-l", "TAIL"], check=True)
    wait_for_pane_text(session, "\nTAIL\n")
    press(session, "F5")
    wait_for_cursor_column(session, 0)
    subprocess.run(["tmux", "send-keys", "-t", session, "-l", "HEAD"], check=True)
    captures.append("=== REMAPPED EDITOR ===\n" + wait_for_pane_text(session, "HEADTAIL"))
    press(session, "C-c")
    wait_for_pane_text(session, "F2 send", absent=("HEADTAIL",))
    return {
        "model": "F6",
        "resume": "F7",
        "sort": "runs",
        "tools": "f10 collapse",
        "editor": "HEADTAIL",
    }


def check_yank(session):
    """Type, wait for the text to render, then press: keys sent together can race."""
    typed = ["tmux", "send-keys", "-t", session, "-l"]
    subprocess.run([*typed, "QRING"], check=True)
    wait_for_pane_text(session, "QRING")
    press(session, "C-u")
    wait_for_pane_text(session, "F2 send", absent=("QRING",))
    subprocess.run([*typed, "check-"], check=True)
    wait_for_pane_text(session, "check-")
    subprocess.run([*typed, "\x1b[49;3u"], check=True)
    wait_for_pane_text(session, "check-QRING")
    press(session, "C-u")
    wait_for_pane_text(session, "F2 send", absent=("check-QRING",))


def check_search(session, captures):
    press(session, "M-s")
    wait_for_pane_text(session, "Search 0/0")
    subprocess.run(["tmux", "send-keys", "-t", session, "-l", "search match"], check=True)
    wait_for_pane_text(session, "Search 1/2")
    press(session, "Enter")
    captures.append(wait_for_pane_text(session, "Search 2/2"))
    press(session, "Enter")
    wait_for_pane_text(session, "Search 1/2")
    press(session, "Escape")
    wait_for_pane_text(session, "F2 send", absent=("Search 1/2",))


def check_use_once(session, server, captures):
    press(session, "F6")
    picker = wait_for_pane_text(session, "Select Model", "F9 Use once")
    captures.append("=== REMAPPED USE ONCE PICKER ===\n" + picker)
    subprocess.run(["tmux", "send-keys", "-t", session, "-l", "review"], check=True)
    wait_for_pane_text(session, "review", "Effort low / high")
    press(session, "F9")
    staged = wait_for_pane_text(
        session, "Once · (probe) review · low · 128k", absent=("Select Model",)
    )
    captures.append("=== REMAPPED USE ONCE STRIP ===\n" + staged)
    send(session, "/thinking", "F2")
    wait_for_pane_text(session, "Once · (probe) review", "Ctrl+G once", "* low")
    press(session, "Down")
    press(session, "C-g")
    updated = wait_for_pane_text(
        session, "Once · (probe) review · high · 128k", absent=("Ctrl+G once",)
    )
    captures.append("=== REMAPPED USE ONCE HIGH ===\n" + updated)
    send(session, "ONCE_TOOL", "F2")
    done_once = wait_for_pane_text(session, "ONCE_REVIEW_DONE", "idle ·", absent=("Once ·",))
    captures.append("=== USE ONCE TOOL RUN ===\n" + done_once)
    send(session, "ONCE_FOLLOWUP", "F2")
    done_daily = wait_for_pane_text(session, "ONCE_DAILY_DONE", "idle ·")
    captures.append("=== USE ONCE REVERTED ===\n" + done_daily)
    trace = json.loads((server.db_path.parent / "once_requests.json").read_text())
    assert len(trace) == 3, trace
    assert trace[0]["model"] == trace[1]["model"] == "probe:review", trace
    assert trace[0]["effort"] == trace[1]["effort"] == "high", trace
    assert trace[0]["window"] == trace[1]["window"] == 128_000, trace
    assert trace[0]["inputs"] == ["ONCE_TOOL"], trace
    assert trace[1]["inputs"] == [], trace
    assert trace[0]["run"] == trace[1]["run"], trace
    assert trace[0]["run"], trace
    assert trace[2]["model"] == "probe:daily", trace
    assert trace[2]["effort"] == "medium", trace
    assert trace[2]["window"] == 64_000, trace
    assert trace[2]["inputs"] == ["ONCE_FOLLOWUP"], trace
    assert trace[2]["run"] != trace[0]["run"], trace
    return {
        "models": [row["model"] for row in trace],
        "efforts": [row["effort"] for row in trace],
        "windows": [row["window"] for row in trace],
        "inputs": [row["inputs"] for row in trace],
    }


def _queue_batched_messages(session, gate, captures):
    try:
        press(session, "C-c")
        wait_for_pane_text(session, _STEER_SHELL_MARKER, absent=("USE_NEW_PLAN", "NEXT_ONE"))
        for text, key, marker in (
            ("USE_NEW_PLAN", "F2", "Steering · USE_NEW_PLAN"),
            ("USE_DETAIL", "F2", "Steering · USE_DETAIL"),
            ("NEXT_ONE", "F3", "(+1 more)"),
            ("NEXT_TWO", "F3", "(+2 more)"),
        ):
            send(session, text, key)
            wait_for_pane_text(session, marker)
        press(session, "M-s")
        wait_for_pane_text(session, "Search 0/0")
        subprocess.run(["tmux", "send-keys", "-t", session, "-l", "follow_up_received"], check=True)
        waiting = wait_for_pane_text(session, "follow_up_received", "Search 0/0")
        assert "Search 0/0" in waiting, waiting
    finally:
        gate.write_text("go", encoding="utf-8")
    captures.append(wait_for_pane_text(session, "Search 1/1"))
    press(session, "Escape")
    done = wait_for_pane_text(
        session,
        "FOLLOW_UP_RECEIVED",
        "BOTH_STEERS_RECEIVED",
        "idle ·",
        absent=("Search 1/1",),
    )
    assert "BOTH_STEERS_RECEIVED" in done, done
    assert done.count("FOLLOW_UP_RECEIVED") == 1, done
    captures.append("=== BATCHED MESSAGES ===\n" + done)


def check_remapped_queue(env, workspace, captures):
    home = env.tmp_dir / "remap-home"
    home.mkdir()
    (home / "config.toml").write_text('[keybindings]\n"app.message.followUp" = "ctrl+oops"\n')
    rejected = subprocess.run(
        [str(env.py_bin), "--sessions", "--no-trust", "-w", str(workspace)],
        env=clean_env({"PY_HOME": str(home)}),
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert rejected.returncode == 1, rejected
    assert rejected.stderr.strip() == (
        "Error: keybindings: Unknown key 'ctrl+oops'. Try alt+enter, ctrl+q or f2."
    ), rejected
    config = (
        'follow_up_mode = "all"\n[keybindings]\n'
        '"tui.input.submit" = "f2"\n'
        '"app.message.followUp" = "f3"\n'
        '"app.message.dequeue" = "f4"\n'
        '"tui.editor.yank" = "alt+1"\n'
        '"tui.editor.cursorLineStart" = "f5"\n'
        '"tui.altScreen.previousPrompt" = "f14"\n'
        '"tui.altScreen.halfPageDown" = "f13"\n'
        '"app.model.select" = "f6"\n'
        '"app.session.resume" = "f7"\n'
        '"app.session.toggleSort" = "f8"\n'
        '"tui.altScreen.search" = "alt+s"\n'
        '"app.tools.expand" = "f10"\n'
        '"app.models.useOnce" = "f9"\n'
        '"tui.select.confirm" = "f11"\n'
        '"tui.select.cancel" = "f12"\n'
    )
    (home / "config.toml").write_text(config)
    with (
        loopback_server(env, "together", steering_mode="all") as srv,
        tmux_py_session(
            env,
            "remapped",
            ["--connect", srv.url, "-w", str(workspace), "-s", "all-queues"],
            extra_env={"PY_HOME": str(home)},
        ) as session,
    ):
        wait_for_pane_text(session, "F2 send")
        subprocess.run(
            ["tmux", "resize-window", "-t", session, "-x", "120", "-y", "106"], check=True
        )
        send(session, "/hotkeys", "F2")
        expected_hotkeys = (
            ('"app.suspend" = "f8"', "requires shell job control"),
            ("F2", "Send or steer"),
            ("F3", "Queue a follow-up"),
            ("F4", "Edit queued"),
            ("Alt+1", "Yank latest"),
            ("Alt+Y", "Cycle deletions after yank"),
            ("F6", "Open model picker"),
            ("F14 / Alt+J / Ctrl+Shift+Down", "Jump to previous / next user message"),
            ("Alt+I / Ctrl+Shift+O", "Previous filter"),
            ("F13", "Scroll by half a page"),
            ("F10", "Expand or collapse tool output"),
            ("F12", "Close modal"),
        )
        hotkeys = wait_for_pane_text(
            session,
            "Queue a follow-up after the turn",
            *(item for pair in expected_hotkeys for item in pair),
        )
        for key, label in expected_hotkeys:
            assert any(key in line and label in line for line in hotkeys.splitlines()), hotkeys
        check_yank(session)
        captures.append("=== REMAPPED HOTKEYS ===\n" + hotkeys)
        check_search(session, captures)
        gate = srv.db_path.parent / "release_steer"
        gate.unlink(missing_ok=True)
        try:
            send(session, "STEER_TOOL", "F2")
            wait_for_pane_text(session, _STEER_SHELL_MARKER)
            send(session, "USE_NEW_PLAN", "F2")
            wait_for_pane_text(session, "Steering · USE_NEW_PLAN")
            send(session, "NEXT_ONE", "F3")
            both = wait_for_pane_text(
                session,
                "Queued #1: NEXT_ONE",
                "F2 steer · F3 follow-up",
                "f4 to edit",
            )
            assert "F2 steer · F3 follow-up" in both, both
            assert "f4 to edit" in both, both
            press(session, "F4")
            draft = wait_for_pane_text(
                session,
                "NEXT_ONE",
                "USE_NEW_PLAN",
                absent=("Steering ·", "Queued #1"),
            )
            assert "Steering ·" not in draft, draft
            assert "Queued #1" not in draft, draft
            assert "USE_NEW_PLAN" in draft, draft
            captures.append("=== REMAPPED RESTORE ===\n" + draft)
            _queue_batched_messages(session, gate, captures)
        finally:
            if not gate.exists():
                gate.write_text("go", encoding="utf-8")
        proof = assert_requests(
            srv,
            [["STEER_TOOL"], ["USE_NEW_PLAN", "USE_DETAIL"], ["NEXT_ONE\n\nNEXT_TWO"]],
            [0, 0, 1],
        )
        proof["shortcuts"] = check_shortcuts(session, captures)
        proof["use_once"] = check_use_once(session, srv, captures)
        send(session, "/quit", "F2")
        wait_for_tmux_exit(session)
    return {
        **proof,
        "invalid_key": rejected.stderr.strip(),
        "submit": "F2",
        "follow_up": "F3",
        "dequeue": "F4",
    }
