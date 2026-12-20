"""Job control checks for the tmux session picker journey."""

import subprocess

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
