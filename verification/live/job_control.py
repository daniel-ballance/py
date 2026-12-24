"""Job control checks for the tmux session picker journey."""

import subprocess
import time

from verification.live.env import BuiltWheelEnv, send_tmux_line, wait_for_pane_text


def configure_shortcuts(env: BuiltWheelEnv) -> None:
    home = env.tmp_dir / "tmux-home-modals"
    home.mkdir(exist_ok=True)
    (home / "config.toml").write_text(
        '[keybindings]\n"app.suspend"="ctrl+z"\n"tui.editor.undo"="ctrl+minus"\n'
        '"app.session.deleteNoninvasive"="f7"\n'
    )


def check_suspend(session: str, captures: list[str]) -> None:
    subprocess.run(["tmux", "send-keys", "-t", session, "C-z"], check=True)
    captures.append(wait_for_pane_text(session, "Stopped"))
    send_tmux_line(session, "fg")
    wait_for_pane_text(session, "esc interrupt")


def check_latest_prompt(session: str, captures: list[str]) -> None:
    subprocess.run(["tmux", "resize-window", "-t", session, "-x", "120", "-y", "40"], check=True)
    send_tmux_line(session, "Resolve alignment")
    wait_for_pane_text(session, "ECHO_OK: turn 3")
    send_tmux_line(session, "/resume")
    wait_for_pane_text(session, "Sessions · sort")
    subprocess.run(["tmux", "send-keys", "-t", session, "C-p"], check=True)
    paths = wait_for_pane_text(session, "Runtime workspace:", "prompts, names")
    rows = [line for line in paths.splitlines() if "│" in line and "srv-modals/workspace" in line]
    assert len(rows) == 1, paths
    assert "Runtime workspace:" in rows[0], paths
    assert paths.index("Runtime workspace:") < paths.index("prompts, names"), paths
    captures.append(paths)
    subprocess.run(["tmux", "send-keys", "-t", session, "F7"], check=True)
    captures.append(wait_for_pane_text(session, "Cannot delete the active session"))
    subprocess.run(["tmux", "send-keys", "-t", session, "-l", "alignment"], check=True)
    latest = wait_for_pane_text(session, "· Resolve alignment", "Seed session for modals")
    assert "Seed session for modals" in latest, latest
    captures.append("=== LATEST PROMPT ===\n" + latest)
    subprocess.run(["tmux", "send-keys", "-t", session, "Escape"], check=True)
    wait_for_pane_text(session, "esc interrupt", absent=("Sessions · sort",))
    subprocess.run(["tmux", "resize-window", "-t", session, "-x", "60", "-y", "18"], check=True)
    time.sleep(0.3)
