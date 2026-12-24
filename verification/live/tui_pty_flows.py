"""Real tmux PTY live journeys driving the built-wheel `py` binary."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from verification.live.env import (
    BuiltWheelEnv,
    clean_env,
    loopback_server,
    send_tmux_line,
    sha256_file,
    tmux_py_session,
    wait_for_pane_text,
    wait_for_tmux_exit,
)
from verification.live.job_control import check_latest_prompt, check_suspend, configure_shortcuts
from verification.live.queue_flows import check_queue, check_remapped_queue


def _save_capture(artifact_dir: Path, filename: str, sections: list[str]) -> dict[str, Any]:
    capture_path = artifact_dir / filename
    capture_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return {
        "passed": True,
        "capture_file": capture_path.name,
        "capture_sha256": sha256_file(capture_path),
        "session_cleaned": True,
    }


def _verify_persisted_turn(env: BuiltWheelEnv, workspace: Path, db_path: Path, thread: str) -> None:
    probe = env.tmp_dir / f"check-db-{thread}.py"
    probe.write_text(
        "\n".join(
            [
                "import asyncio",
                "from pathlib import Path",
                "from pydantic_ai.models.function import FunctionModel",
                "from py_agent.config import PySettings",
                "from py_agent.core.session import LocalRuntime",
                "async def check() -> None:",
                (
                    f"    settings = PySettings(workspace=Path({str(workspace)!r}), "
                    f"enabled_plugins=(), session_db=Path({str(db_path)!r}))"
                ),
                "    async def noop(m, i): yield 'ok'",
                "    rt = LocalRuntime(settings, model=FunctionModel(stream_function=noop))",
                "    async with rt:",
                f"        snap = str(await rt.load_messages_snapshot({thread!r}))",
                "    assert 'TOOL_RESULT: hello.py prints 42.' in snap, snap",
                "    assert 'ECHO_OK:' in snap, snap",
                "    assert 'py.code_group' in snap and '@@ -1 +1 @@' in snap, snap",
                "asyncio.run(check())",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        [str(env.venv_python), "-I", str(probe)],
        cwd=env.tmp_dir,
        env=clean_env(),
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )


_EMBLEM_ROWS = ("▀▀▀ ▄", "█▀▀▀█", "▀ ▀▀▀")


def _assert_emblem_whole(pane: str) -> None:
    """Require the 5-cell emblem rows on consecutive lines, never split by wrapped hints."""
    lines = [line.strip() for line in pane.splitlines()]
    starts = [i for i, line in enumerate(lines) if line.startswith(_EMBLEM_ROWS[0])]
    assert any(
        all(lines[i + k].startswith(row) for k, row in enumerate(_EMBLEM_ROWS))
        for i in starts
        if i + len(_EMBLEM_ROWS) <= len(lines)
    ), pane


def run_tmux_boot_resize_quit(env: BuiltWheelEnv, artifact_dir: Path) -> dict[str, Any]:
    workspace = env.tmp_dir / "tmux-boot-ws"
    workspace.mkdir(parents=True, exist_ok=True)
    db_path = env.tmp_dir / "tmux-boot.db"
    codex_home = env.tmp_dir / "tmux-boot-codex"
    codex_home.mkdir(parents=True, exist_ok=True)
    (codex_home / "auth.json").write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": "test-access",
                    "refresh_token": "test-refresh",
                    "account_id": "test-account",
                }
            }
        ),
        encoding="utf-8",
    )
    captures: list[str] = []
    with tmux_py_session(
        env,
        "boot",
        ["-w", str(workspace)],
        extra_env={"PY_SESSION_DB": str(db_path), "CODEX_HOME": str(codex_home)},
    ) as session:
        subprocess.run(["tmux", "send-keys", "-t", session, "-l", "early draft"], check=True)
        initial = wait_for_pane_text(session, "esc interrupt")
        _assert_emblem_whole(initial)
        captures.append("=== INITIAL (120x40) ===\n" + initial)
        typed = wait_for_pane_text(session, "early draft")
        captures.append("=== EARLY TYPED ===\n" + typed)
        subprocess.run(["tmux", "send-keys", "-t", session, "C-l"], check=True)
        wait_for_pane_text(session, "Select Model")
        subprocess.run(["tmux", "send-keys", "-t", session, "-l", "earlyfilter"], check=True)
        filtered = wait_for_pane_text(
            session, "Select Model", "earlyfilter", "No matches", absent=("Loading models",)
        )
        assert "Select Model" in filtered, filtered
        captures.append("=== EARLY FILTER ===\n" + filtered)
        subprocess.run(["tmux", "send-keys", "-t", session, "Escape"], check=True)
        wait_for_pane_text(session, "early draft", absent=("Select Model",))
        subprocess.run(
            ["tmux", "resize-window", "-t", session, "-x", "44", "-y", "30"],
            check=True,
            capture_output=True,
        )
        time.sleep(0.25)
        narrow = wait_for_pane_text(session, "ctrl+c twice quit", "early draft")
        _assert_emblem_whole(narrow)
        assert "early draft" in narrow, narrow
        captures.append("=== NARROW (44x30) ===\n" + narrow)
        subprocess.run(["tmux", "resize-window", "-t", session, "-x", "60", "-y", "18"], check=True)
        time.sleep(0.25)
        compact = wait_for_pane_text(session, "f1 palette", "! shell", "early draft")
        _assert_emblem_whole(compact)
        assert "! shell" in compact, compact
        assert "early draft" in compact, compact
        captures.append("=== COMPACT STARTUP ===\n" + compact)
        subprocess.run(["tmux", "resize-window", "-t", session, "-x", "90", "-y", "30"], check=True)
        time.sleep(0.25)
        subprocess.run(["tmux", "send-keys", "-t", session, "C-c"], check=True)
        wait_for_pane_text(session, "esc interrupt", absent=("early draft",))
        send_tmux_line(session, "/help")
        captures.append(
            "=== RESIZE (90x30) + /help ===\n" + wait_for_pane_text(session, "/sessions")
        )
        subprocess.run(
            ["tmux", "resize-window", "-t", session, "-x", "60", "-y", "18"],
            check=True,
            capture_output=True,
        )
        time.sleep(0.25)
        captures.append("=== COMPACT (60x18) ===\n" + wait_for_pane_text(session, "idle"))
        send_tmux_line(session, "/quit")
        wait_for_tmux_exit(session)
    return _save_capture(artifact_dir, "tmux_boot_resize.txt", captures)


def run_tmux_turn_stream_and_tools(env: BuiltWheelEnv, artifact_dir: Path) -> dict[str, Any]:
    client_ws = env.tmp_dir / "tmux-turn-ws"
    client_ws.mkdir(parents=True, exist_ok=True)
    captures: list[str] = []
    with loopback_server(env, "turn") as srv:
        with tmux_py_session(
            env,
            "turn",
            ["--connect", srv.url, "-w", str(client_ws), "-s", "live-turn-1"],
        ) as session:
            wait_for_pane_text(session, "esc interrupt")
            send_tmux_line(session, "TOOL_CHECK")
            pane_turn1 = wait_for_pane_text(session, "TOOL_RESULT: hello.py prints 42.")
            captures.append("=== TURN 1 (TOOL + STREAM) ===\n" + pane_turn1)
            send_tmux_line(session, "Follow up question")
            pane_turn2 = wait_for_pane_text(
                session,
                "ECHO_OK:",
                "final quote",
                "idle",
                absent=("esc to cancel", "Responding ·"),
            )
            assert "ECHO_OK:" in pane_turn2, pane_turn2
            for rendered in ("• first row", "• last row", "final quote"):
                assert pane_turn2.count(rendered) == 1, pane_turn2
            captures.append("=== TURN 2 (FOLLOW UP) ===\n" + pane_turn2)
            send_tmux_line(session, "EDIT_CHECK")
            wait_for_pane_text(session, "    next_row\n")
            edited = wait_for_pane_text(
                session,
                "1 +print(43)",
                "-print(42)",
                "codemode · 2 calls",
                "✓ read hello.py",
                "✓ edit hello.py",
                "Script output",
            )
            first = next(line for line in edited.splitlines() if line.strip() == "top_row")
            second = next(line for line in edited.splitlines() if line.strip() == "next_row")
            assert first.index("top_row") == second.index("next_row") >= 4, edited
            assert "codemode · 2 calls" in edited, edited
            assert "✓ read hello.py" in edited, edited
            assert "✓ edit hello.py" in edited, edited
            assert "Script output" in edited, edited
            assert "file_echo" not in edited, edited
            assert "edit_echo" not in edited, edited
            assert "1 +print(43)" in edited, edited
            assert "-print(42)" in edited, edited
            captures.append("=== NESTED EDIT ===\n" + edited)
            send_tmux_line(session, "MISSING_CHECK")
            missing = wait_for_pane_text(session, "✗ read missing.txt")
            assert "✓ read missing.txt" not in missing, missing
            captures.append("=== MISSING FILE ===\n" + missing)
            send_tmux_line(session, "/quit")
            wait_for_tmux_exit(session)
        srv_ws, srv_db = srv.workspace, srv.db_path
    _verify_persisted_turn(env, srv_ws, srv_db, "live-turn-1")
    with (
        loopback_server(env, "turn") as reopened,
        tmux_py_session(
            env, "replay", ["--connect", reopened.url, "-w", str(client_ws), "-s", "live-turn-1"]
        ) as session,
    ):
        saved = wait_for_pane_text(
            session,
            "✗ read missing.txt",
            "codemode · 2 calls",
            "✓ read hello.py",
            "✓ edit hello.py",
            "1 -print(42)",
            "1 +print(43)",
            "Script output",
            "top_row",
            "next_row",
        )
        assert "file_echo" not in saved, saved
        assert "edit_echo" not in saved, saved
        captures.append("=== SPLIT CARDS AFTER RESTART ===\n" + saved)
        delivery = check_queue(session, reopened, captures)
        send_tmux_line(session, "/quit")
        wait_for_tmux_exit(session)
    remapped = check_remapped_queue(env, client_ws, captures)
    return {
        **_save_capture(artifact_dir, "tmux_turn_tools.txt", captures),
        "delivery": delivery,
        "remapped": remapped,
    }


def run_tmux_composer_slash_and_at_files(env: BuiltWheelEnv, artifact_dir: Path) -> dict[str, Any]:
    client_ws = env.tmp_dir / "tmux-composer-ws"
    client_ws.mkdir(parents=True, exist_ok=True)
    captures: list[str] = []
    with (
        loopback_server(env, "composer") as srv,
        tmux_py_session(
            env,
            "composer",
            ["--connect", srv.url, "-w", str(client_ws), "-s", "attached"],
        ) as session,
    ):
        wait_for_pane_text(session, "esc interrupt")
        send_tmux_line(session, "!printf SHELL_INCLUDED_1")
        captures.append("=== ! SHELL ===\n" + wait_for_pane_text(session, "SHELL_INCLUDED_1"))
        send_tmux_line(session, "!printf '    first\\n    second\\n'")
        shell = wait_for_pane_text(session, "    second\n")
        rows = shell.splitlines()
        first = next(line for line in rows if line.strip() == "first")
        second = next(line for line in rows if line.strip() == "second")
        assert first.index("first") == second.index("second") >= 4, shell
        captures.append("=== INDENTED OUTPUT ===\n" + shell)
        send_tmux_line(session, "!!printf SHELL_EXCLUDED_2")
        captures.append("=== !! SHELL ===\n" + wait_for_pane_text(session, "SHELL_EXCLUDED_2"))
        subprocess.run(
            ["tmux", "send-keys", "-t", session, "-l", "ATTACH_CHECK @alpha"],
            check=True,
        )
        wait_for_pane_text(session, "ATTACH_CHECK @alpha", "alpha.txt")
        subprocess.run(["tmux", "send-keys", "-t", session, "Tab"], check=True)
        wait_for_pane_text(session, "ATTACH_CHECK @alpha.txt")
        subprocess.run(["tmux", "send-keys", "-t", session, "Enter"], check=True)
        prompt = "ATTACH_CHECK @alpha.txt"
        live = wait_for_pane_text(session, "SEEN_ATTACHMENT: alpha.txt verified.", prompt)
        assert prompt in live, live
        assert "referenced_file" not in live, live
        assert "MARKER_ALPHA_99" not in live, live
        captures.append("=== @FILE ATTACH ===\n" + live)
        send_tmux_line(session, "/quit")
        wait_for_tmux_exit(session)
    with (
        loopback_server(env, "composer") as restarted,
        tmux_py_session(
            env,
            "attachment-replay",
            ["--connect", restarted.url, "-w", str(client_ws), "--resume", "attached"],
        ) as session,
    ):
        replay = wait_for_pane_text(session, "SEEN_ATTACHMENT: alpha.txt verified.", prompt)
        assert replay.count(prompt) == 1, replay
        for hidden in ("MARKER_ALPHA_99", "referenced_file", "TUI client"):
            assert hidden not in replay, replay
        captures.append("=== ATTACHMENT AFTER RESTART ===\n" + replay)
        send_tmux_line(session, "/quit")
        wait_for_tmux_exit(session)
    return {
        **_save_capture(artifact_dir, "tmux_composer_slash.txt", captures),
        "replayed_prompt": prompt,
    }


def _check_tree(session: str, captures: list[str]) -> None:
    send_tmux_line(session, "/tree")
    tree = wait_for_pane_text(session, "· Resol", "Session Tree", "Seed session for modals")
    assert "Session Tree" in tree, tree
    assert "Seed session for modals" in tree, tree
    captures.append("=== /tree ===\n" + tree)
    subprocess.run(["tmux", "send-keys", "-t", session, "C-u"], check=True)
    filtered = wait_for_pane_text(session, "Filter: userOnly", "Seed session for modals")
    assert "Seed session for modals" in filtered, filtered
    captures.append("=== userOnly ===\n" + filtered)
    subprocess.run(["tmux", "send-keys", "-t", session, "C-a"], check=True)
    same = wait_for_pane_text(
        session, "Filter: all · same as default in Py", "Seed session for modals"
    )
    captures.append("=== all ===\n" + same)
    subprocess.run(["tmux", "send-keys", "-t", session, "Escape"], check=True)
    wait_for_pane_text(session, "idle", absent=("Session Tree",))


def run_tmux_modals_model_session_tree(env: BuiltWheelEnv, artifact_dir: Path) -> dict[str, Any]:
    client_ws = env.tmp_dir / "tmux-modals-ws"
    client_ws.mkdir(parents=True, exist_ok=True)
    captures: list[str] = []
    configure_shortcuts(env)
    with (
        loopback_server(env, "modals") as srv,
        tmux_py_session(
            env,
            "modals",
            ["--connect", srv.url, "-w", str(client_ws), "-s", "modal-seed-1"],
            job_control=True,
        ) as session,
    ):
        wait_for_pane_text(session, "esc interrupt")
        check_suspend(session, captures)
        send_tmux_line(session, "Seed session for modals")
        wait_for_pane_text(session, "ECHO_OK:")

        subprocess.run(["tmux", "send-keys", "-t", session, "F1"], check=True)
        captures.append("=== F1 ===\n" + wait_for_pane_text(session, "Switch model"))
        subprocess.run(["tmux", "send-keys", "-t", session, "-l", "modals"], check=True)
        match = wait_for_pane_text(session, "Resume session: Seed session for modals")
        captures.append("=== F1 PROMPT SEARCH ===\n" + match)
        subprocess.run(["tmux", "send-keys", "-t", session, "Escape"], check=True)
        wait_for_pane_text(session, "esc interrupt", absent=("Switch model",))
        send_tmux_line(session, "/model")
        captures.append("=== /model ===\n" + wait_for_pane_text(session, "Select Model"))
        subprocess.run(["tmux", "send-keys", "-t", session, "Escape"], check=True)
        wait_for_pane_text(session, "esc interrupt", absent=("Select Model",))

        send_tmux_line(session, "/sessions")
        captures.append("=== /sessions ===\n" + wait_for_pane_text(session, "modal-seed-1"))

        send_tmux_line(session, "/resume")
        subprocess.run(["tmux", "resize-window", "-t", session, "-x", "60", "-y", "18"], check=True)
        time.sleep(0.3)
        picker = wait_for_pane_text(session, "Sessions", "Seed session for modals", "1 run")
        assert "Seed session for modals" in picker, picker
        assert "1 run" in picker, picker
        captures.append("=== /resume 60x18 ===\n" + picker)
        subprocess.run(["tmux", "send-keys", "-t", session, "Escape"], check=True)
        wait_for_pane_text(session, "idle", absent=("Sessions",))

        check_latest_prompt(session, captures)
        send_tmux_line(session, "/scoped-models")
        captures.append("=== Scoped 60x18 ===\n" + wait_for_pane_text(session, "[ ]"))
        subprocess.run(["tmux", "send-keys", "-t", session, "Escape"], check=True)
        wait_for_pane_text(session, "idle", absent=("[ ]",))
        _check_tree(session, captures)

        send_tmux_line(session, "/quit")
        wait_for_pane_text(session, "job-shell")
        send_tmux_line(session, "exit")
        wait_for_tmux_exit(session)
    return _save_capture(artifact_dir, "tmux_modals.txt", captures)
