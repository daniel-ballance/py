"""Isolated wheel environment, loopback AG-UI server, and tmux PTY helpers."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STRIPPED_ENV_PREFIXES = ("PY_", "OTEL_", "LOGFIRE_")
TMUX_POLL_TIMEOUT_SECONDS = 15.0

_LOOPBACK_SERVER_CODE = """
import asyncio
import json
import socket
import sys
from pathlib import Path

import uvicorn
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import create_http_app


class ReadyServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.ready = asyncio.Event()

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        self.ready.set()


async def main() -> None:
    ws = Path(sys.argv[1])
    db_path = Path(sys.argv[2])
    ready_file = Path(sys.argv[3])
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "hello.py").write_text("print(42)\\n", encoding="utf-8")
    (ws / "alpha.txt").write_text("MARKER_ALPHA_99\\n", encoding="utf-8")

    async def stream_fn(messages, info):
        _ = info
        last_text = str(messages[-1])
        first_user = str(messages[0])
        if "STEER_TOOL" in last_text or "RESTORE_TOOL" in last_text:
            seconds = 3 if "STEER_TOOL" in last_text else 12
            args = json.dumps({"code": f"await shell(command='sleep {seconds}')"})
            yield {0: DeltaToolCall(name="run_code", json_args=args)}
            return
        if "USE_NEW_PLAN" in last_text:
            parts = [p for m in messages for p in m.parts if p.part_kind in
                     ("tool-return", "user-prompt", "text", "tool-call")]
            kinds = [p.part_kind for p in parts[-3:]]
            expected = ["tool-call", "tool-return", "user-prompt"]
            if kinds == expected and parts[-2].tool_name == "run_code":
                yield "STEER_RECEIVED_BEFORE_FINISH"
            else:
                yield f"UNEXPECTED_SECOND_TURN: {kinds}"
            return
        if "LONG_TURN_CHECK" in first_user:
            rounds = len(messages) // 2
            if rounds >= 51:
                yield "Long turn complete."
            else:
                args = json.dumps({"code": str(rounds)})
                yield {0: DeltaToolCall(name="run_code", json_args=args)}
            return
        if "TOOL_CHECK" in last_text and len(messages) == 1:
            code = '{"code": "await read_file(path=\\'hello.py\\')"}'
            yield {0: DeltaToolCall(name="run_code", json_args=code)}
            return
        if "TOOL_CHECK" in first_user and len(messages) == 3:
            if "print(42)" in last_text:
                yield "TOOL_RESULT: hello.py prints 42."
            else:
                yield f"TOOL_MISSING_OUTPUT: {last_text}"
            return
        if "MISSING_CHECK" in last_text and messages[-1].parts[0].part_kind == "user-prompt":
            args = json.dumps({"code": "await read_file(path='missing.txt')"})
            yield {0: DeltaToolCall(name="run_code", json_args=args)}
            return
        if "EDIT_CHECK" in last_text and messages[-1].parts[0].part_kind == "user-prompt":
            edit = (
                "await read_file(path='hello.py')\\n"
                "print('    top_row')\\nprint('    next_row')\\n"
                "await edit_file(path='hello.py', old_text='print(42)', new_text='print(43)')"
            )
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": edit}))}
            return
        if "ATTACH_CHECK" in last_text:
            if "MARKER_ALPHA_99" in last_text:
                yield "SEEN_ATTACHMENT: alpha.txt verified."
            else:
                yield "MISSING_ATTACHMENT"
            return
        yield f"ECHO_OK: turn {len(messages)}"

    settings = PySettings(workspace=ws, enabled_plugins=(), session_db=db_path)
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    config = uvicorn.Config(create_http_app(runtime), host="127.0.0.1", port=0, log_level="error")
    server = ReadyServer(config)
    with config.bind_socket() as listener:
        port = listener.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[listener]))
        await server.ready.wait()
        ready_file.write_text(json.dumps({"url": f"http://127.0.0.1:{port}"}), encoding="utf-8")
        await task


asyncio.run(main())
"""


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
def loopback_server(env: BuiltWheelEnv, name: str) -> Generator[LoopbackServerInfo]:
    """Run a deterministic built-wheel AG-UI server over loopback TCP."""
    run_root = env.tmp_dir / f"srv-{name}"
    run_root.mkdir(parents=True, exist_ok=True)
    ws = run_root / "workspace"
    db_path = run_root / "sessions.db"
    ready_file = run_root / "ready.json"
    ready_file.unlink(missing_ok=True)
    script = run_root / "server.py"
    script.write_text(_LOOPBACK_SERVER_CODE.strip() + "\n", encoding="utf-8")
    proc = subprocess.Popen(
        [str(env.venv_python), "-I", str(script), str(ws), str(db_path), str(ready_file)],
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


def wait_for_pane_text(
    session: str, expected: str, *, timeout: float = TMUX_POLL_TIMEOUT_SECONDS
) -> str:
    deadline = time.monotonic() + timeout
    last_pane = ""
    while time.monotonic() < deadline:
        cap = subprocess.run(
            ["tmux", "capture-pane", "-t", session, "-p"],
            capture_output=True,
            text=True,
            check=False,
        )
        if cap.returncode == 0:
            last_pane = cap.stdout
            if expected in last_pane:
                return last_pane
        time.sleep(0.15)
    msg = f"Timed out waiting for {expected!r} in tmux pane:\n{last_pane}"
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
    launch_cmd = f"{' '.join(env_parts)} {' '.join(cmd_parts)}"
    try:
        subprocess.run(
            ["tmux", "new-session", "-d", "-s", session, "-x", "120", "-y", "40", launch_cmd],
            check=True,
            capture_output=True,
            text=True,
        )
        yield session
    finally:
        subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True, check=False)
    probe = subprocess.run(["tmux", "has-session", "-t", session], capture_output=True, check=False)
    if probe.returncode == 0:
        msg = f"Leftover tmux session still alive: {session}"
        raise RuntimeError(msg)
