"""Isolated wheel environment, loopback AG-UI server, and tmux PTY helpers."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STRIPPED_ENV_PREFIXES = ("PY_", "OTEL_", "LOGFIRE_")
TMUX_POLL_TIMEOUT_SECONDS = 15.0
TMUX_POLL_INTERVAL_SECONDS = 0.05


@dataclass(frozen=True, slots=True)
class BuiltWheelEnv:
    """Isolated venv outside the checkout containing the built wheel and locked deps."""

    tmp_dir: Path
    venv_dir: Path
    venv_python: Path
    py_bin: Path
    wheel_path: Path
    wheel_sha256: str


@dataclass(frozen=True, slots=True)
class LoopbackServerInfo:
    """Running deterministic loopback AG-UI HTTP server backed by the built wheel."""

    url: str
    workspace: Path
    db_path: Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        key: value for key, value in os.environ.items() if not key.startswith(STRIPPED_ENV_PREFIXES)
    }
    env["PYDANTIC_AI_NO_BANNER"] = "1"
    env["PY_OFFLINE_MODELS"] = "1"
    if extra is not None:
        env.update(extra)
    return env


def git_head_sha() -> str:
    probe = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode == 0 and len(probe.stdout.strip()) > 0:
        return probe.stdout.strip()
    return "uncommitted"


def build_isolated_wheel_env(tmp_dir: Path) -> BuiltWheelEnv:
    dist_dir = tmp_dir / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(dist_dir)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = sorted(dist_dir.glob("py-*.whl"))
    if len(wheels) != 1:
        msg = f"Expected exactly 1 built wheel, found {wheels}"
        raise RuntimeError(msg)
    wheel_path = wheels[0]

    req_path = tmp_dir / "requirements.txt"
    subprocess.run(
        [
            "uv",
            "export",
            "--locked",
            "--no-dev",
            "--no-emit-project",
            "--format",
            "requirements.txt",
            "--output-file",
            str(req_path),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    venv_dir = tmp_dir / "venv"
    subprocess.run(
        ["uv", "venv", "--python", "3.15", str(venv_dir)],
        cwd=tmp_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    venv_python = venv_dir / "bin" / "python"
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(venv_python),
            "--require-hashes",
            "-r",
            str(req_path),
        ],
        cwd=tmp_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(venv_python),
            "--no-deps",
            str(wheel_path),
        ],
        cwd=tmp_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    return BuiltWheelEnv(
        tmp_dir=tmp_dir,
        venv_dir=venv_dir,
        venv_python=venv_python,
        py_bin=venv_dir / "bin" / "py",
        wheel_path=wheel_path,
        wheel_sha256=sha256_file(wheel_path),
    )


@contextmanager
def loopback_server(
    env: BuiltWheelEnv,
    name: str,
    *,
    steering_mode: str = "one-at-a-time",
    enable_git: bool = False,
) -> Generator[LoopbackServerInfo]:
    """Run a deterministic built-wheel AG-UI server over loopback TCP."""
    run_root = env.tmp_dir / f"srv-{name}"
    run_root.mkdir(parents=True, exist_ok=True)
    ws = run_root / "workspace"
    db_path = run_root / "sessions.db"
    ready_file = run_root / "ready.json"
    ready_file.unlink(missing_ok=True)
    script = Path(__file__).with_name("loopback_driver.py").resolve()
    cmd = [
        str(env.venv_python),
        "-I",
        str(script),
        str(ws),
        str(db_path),
        str(ready_file),
        steering_mode,
    ]
    if enable_git:
        cmd.append("git")
    proc = subprocess.Popen(
        cmd,
        cwd=run_root,
        env=clean_env({"PY_HOME": str(run_root / "home")}),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if ready_file.exists():
                payload = json.loads(ready_file.read_text(encoding="utf-8"))
                break
            if proc.poll() is not None:
                _, stderr = proc.communicate(timeout=2)
                msg = f"Loopback server exited early ({proc.returncode}): {stderr}"
                raise RuntimeError(msg)
            time.sleep(0.05)
        else:
            msg = f"Timed out waiting for loopback server {name}"
            raise TimeoutError(msg)
        yield LoopbackServerInfo(url=str(payload["url"]), workspace=ws, db_path=db_path)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def capture_pane(session: str, *, escape_sequences: bool = False) -> str:
    cmd = ["tmux", "capture-pane", "-t", session, "-p"]
    if escape_sequences:
        cmd.append("-e")
    cap = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return cap.stdout if cap.returncode == 0 else ""


def wait_for_pane(
    session: str,
    predicate: Callable[[str], bool],
    *,
    timeout: float = TMUX_POLL_TIMEOUT_SECONDS,
    escape_sequences: bool = False,
    description: str = "pane condition",
) -> str:
    deadline = time.monotonic() + timeout
    last_pane = ""
    while time.monotonic() < deadline:
        pane = capture_pane(session, escape_sequences=escape_sequences)
        if pane:
            last_pane = pane
            if predicate(last_pane):
                return last_pane
        time.sleep(TMUX_POLL_INTERVAL_SECONDS)
    msg = f"Timed out waiting for {description} in tmux pane:\n{last_pane}"
    raise TimeoutError(msg)


def wait_for_pane_text(
    session: str,
    expected: str,
    *also: str,
    timeout: float = TMUX_POLL_TIMEOUT_SECONDS,
    absent: tuple[str, ...] = (),
    occurrences: int = 1,
) -> str:
    return wait_for_pane(
        session,
        lambda pane: (
            expected in pane
            and all(item in pane for item in also)
            and pane.count(expected) >= occurrences
            and not any(item in pane for item in absent)
        ),
        timeout=timeout,
        description=repr(expected),
    )


def wait_for_cursor_column(session: str, column: int) -> None:
    """Wait until the terminal cursor, which the focused editor positions, reaches `column`."""
    query = ["tmux", "display-message", "-p", "-t", session, "#{cursor_x}"]
    deadline = time.monotonic() + TMUX_POLL_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if subprocess.check_output(query, text=True).strip() == str(column):
            return
        time.sleep(TMUX_POLL_INTERVAL_SECONDS)
    msg = f"Timed out waiting for cursor column {column}:\n{capture_pane(session)}"
    raise TimeoutError(msg)


def send_tmux_line(session: str, text: str) -> None:
    subprocess.run(["tmux", "send-keys", "-t", session, "-l", text], check=True)
    time.sleep(0.1)
    subprocess.run(["tmux", "send-keys", "-t", session, "Enter"], check=True)


def wait_for_tmux_exit(session: str) -> None:
    deadline = time.monotonic() + TMUX_POLL_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        probe = subprocess.run(
            ["tmux", "has-session", "-t", session],
            capture_output=True,
            check=False,
        )
        if probe.returncode != 0:
            return
        time.sleep(0.15)
    pane = subprocess.run(
        ["tmux", "capture-pane", "-t", session, "-p"], capture_output=True, text=True, check=False
    ).stdout
    msg = f"TUI did not exit cleanly for tmux session {session}:\n{pane}"
    raise TimeoutError(msg)


@contextmanager
def tmux_py_session(
    env: BuiltWheelEnv,
    tag: str,
    cli_args: list[str],
    *,
    extra_env: dict[str, str] | None = None,
    job_control: bool = False,
) -> Generator[str]:
    if shutil.which("tmux") is None:
        msg = "tmux is required for live PTY TUI verification"
        raise RuntimeError(msg)
    session = f"py-live-{tag}-{os.getpid()}-{int(time.time())}"
    home_dir = env.tmp_dir / f"tmux-home-{tag}"
    home_dir.mkdir(parents=True, exist_ok=True)
    env_parts = [
        "env",
        "-u",
        "PY_MODEL",
        "-u",
        "PY_TELEMETRY_ENABLED",
        "PYDANTIC_AI_NO_BANNER=1",
        "PY_OFFLINE_MODELS=1",
        f"PY_HOME={shlex.quote(str(home_dir))}",
    ]
    if extra_env is not None:
        env_parts.extend(f"{k}={shlex.quote(v)}" for k, v in extra_env.items())
    cmd_parts = [shlex.quote(str(env.py_bin)), *(shlex.quote(arg) for arg in cli_args)]
    command = f"{' '.join(env_parts)} {' '.join(cmd_parts)}"
    launch_cmd = "env PS1=job-shell bash --norc -i" if job_control else command
    try:
        subprocess.run(
            ["tmux", "new-session", "-d", "-s", session, "-x", "120", "-y", "40", launch_cmd],
            check=True,
            capture_output=True,
            text=True,
        )
        if job_control:
            wait_for_pane_text(session, "job-shell")
            send_tmux_line(session, command)
        yield session
    finally:
        subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True, check=False)
    probe = subprocess.run(["tmux", "has-session", "-t", session], capture_output=True, check=False)
    if probe.returncode == 0:
        msg = f"Leftover tmux session still alive: {session}"
        raise RuntimeError(msg)
