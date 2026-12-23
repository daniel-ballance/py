"""CLI, headless print/JSON, connected TCP, and Tachyon profiling live flows."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from verification.live.env import ROOT, BuiltWheelEnv, clean_env, loopback_server, sha256_file

MAX_COLD_START_MS = 1000.0
MIN_FLAMEGRAPH_BYTES = 100


def _check_provider_extras(env: BuiltWheelEnv) -> dict[str, int]:
    """Check missing dependencies before invoking an external CLI."""
    missing = str(env.tmp_dir / "unused-provider-cli")
    clean = clean_env(
        {
            "HOME": str(env.tmp_dir),
            "PY_HOME": str(env.tmp_dir / "extras-home"),
            "PY_CLAUDE_CLI_PATH": missing,
            "PY_GOOGLE_AI_CLI_PATH": missing,
        }
    )
    exits = {}
    for name in ("claude", "google-ai"):
        result = subprocess.run(
            [str(env.py_bin), "login", name],
            cwd=env.tmp_dir,
            env=clean,
            input="",
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        if (
            result.returncode != 1
            or result.stdout
            or f"uv sync --extra {name}" not in result.stderr
            or "Traceback" in result.stderr
        ):
            msg = f"Expected an installation hint before login: {result!r}"
            raise AssertionError(msg)
        exits[name] = result.returncode
    return exits


def _check_acp_entrypoints(env: BuiltWheelEnv) -> dict[str, int]:
    """Check that the base wheel keeps ACP stdout clean without the extra."""
    exits = {}
    for command in ("acp", "--acp", "acp --provider claude", "acp --without-plugin subagents"):
        result = subprocess.run(
            [str(env.py_bin), *command.split()],
            cwd=env.tmp_dir,
            env=clean_env(),
            input="",
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if (
            result.returncode != 1
            or result.stdout
            or "uv run --extra acp py acp" not in result.stderr
            or "Traceback" in result.stderr
        ):
            msg = f"Expected an ACP installation hint on stderr only: {result!r}"
            raise AssertionError(msg)
        exits[command] = result.returncode
    return exits


def _check_telemetry_extra(env: BuiltWheelEnv) -> int:
    """Check that the base wheel carries no Logfire and says how to add it when asked."""
    found = "import importlib.util, sys; sys.exit(importlib.util.find_spec('logfire') is not None)"
    probe = subprocess.run(
        [str(env.venv_python), "-c", found],
        cwd=env.tmp_dir,
        env=clean_env(),
        check=False,
        timeout=30,
    )
    if probe.returncode != 0:
        msg = "The base wheel installed Logfire, which every Pydantic model build then imports"
        raise AssertionError(msg)
    result = subprocess.run(
        [str(env.py_bin), "--telemetry", "--sessions"],
        cwd=env.tmp_dir,
        env=clean_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if (
        result.returncode != 1
        or result.stdout
        or "uv run --extra telemetry py --telemetry" not in result.stderr
        or "Traceback" in result.stderr
    ):
        msg = f"Expected a telemetry installation hint on stderr only: {result!r}"
        raise AssertionError(msg)
    return result.returncode


def _check_flag_requires_acp(env: BuiltWheelEnv, flag: str, value: str) -> int:
    """Check that an ACP-only flag outside ACP fails as a CLI error, not a traceback."""
    result = subprocess.run(
        [str(env.py_bin), flag, value],
        cwd=env.tmp_dir,
        env=clean_env(),
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if (
        result.returncode != 2
        or result.stdout
        or f"{flag} requires acp." not in result.stderr
        or "Traceback" in result.stderr
    ):
        msg = f"Expected a {flag} validation error on stderr only: {result!r}"
        raise AssertionError(msg)
    return result.returncode


def _check_legacy_sessions_adopted(env: BuiltWheelEnv) -> str:
    """Check that a project's old .py/sessions.db is copied once to PY_HOME and left unchanged."""
    legacy_ws = env.tmp_dir / "legacy-sessions-ws"
    (legacy_ws / ".py").mkdir(parents=True, exist_ok=True)
    legacy = legacy_ws / ".py" / "sessions.db"
    legacy.touch()
    before = sha256_file(legacy)
    home = env.tmp_dir / "legacy-sessions-home"
    runs = [
        subprocess.run(
            [str(env.py_bin), "--sessions", "-w", str(legacy_ws)],
            cwd=env.tmp_dir,
            env=clean_env({"PY_HOME": str(home)}),
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        for _ in range(2)
    ]
    copies = list((home / "sessions").glob("*/sessions.db"))
    notice = f"Py now keeps sessions.db in {home / 'sessions'}"
    if (
        notice not in runs[0].stderr
        or "Py now keeps" in runs[1].stderr
        or len(copies) != 1
        or sha256_file(legacy) != before
    ):
        msg = f"Expected one adoption notice, one copy and an unchanged legacy file: {runs!r}"
        raise AssertionError(msg)
    return copies[0].parent.name


def run_cli_smoke(env: BuiltWheelEnv, _artifact_dir: Path) -> dict[str, Any]:
    clean = clean_env()
    t0 = time.perf_counter()
    ver = subprocess.run(
        [str(env.py_bin), "--version"],
        cwd=env.tmp_dir,
        env=clean,
        capture_output=True,
        text=True,
        check=True,
    )
    startup_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if "py 0.1.0" not in ver.stdout:
        msg = f"Unexpected --version stdout: {ver.stdout!r}"
        raise AssertionError(msg)
    if startup_ms > MAX_COLD_START_MS:
        msg = f"Built-wheel cold start {startup_ms}ms exceeded {MAX_COLD_START_MS}ms"
        raise AssertionError(msg)

    clean_ws = env.tmp_dir / "clean-readonly-ws"
    clean_ws.mkdir(parents=True, exist_ok=True)
    for flag in ("--plugins", "--skills", "--sessions"):
        subprocess.run(
            [str(env.py_bin), flag, "-w", str(clean_ws)],
            cwd=env.tmp_dir,
            env=clean,
            capture_output=True,
            text=True,
            check=True,
        )
    if (clean_ws / ".py").exists():
        msg = f"Read-only CLI commands created unexpected .py/ directory in {clean_ws}"
        raise AssertionError(msg)

    conflict = subprocess.run(
        [str(env.py_bin), "--serve", "--connect", "http://127.0.0.1:9"],
        cwd=env.tmp_dir,
        env=clean,
        capture_output=True,
        text=True,
        check=False,
    )
    if conflict.returncode == 0 or "Traceback" in conflict.stderr:
        msg = f"Expected clean validation error for --serve --connect: {conflict.stderr!r}"
        raise AssertionError(msg)

    skills = subprocess.run(
        [str(env.py_bin), "--skills", "-w", str(ROOT)],
        cwd=env.tmp_dir,
        env=clean,
        capture_output=True,
        text=True,
        check=True,
    )
    bad = subprocess.run(
        [str(env.py_bin), "--unknown-flag-xyz"],
        cwd=env.tmp_dir,
        env=clean,
        capture_output=True,
        text=True,
        check=False,
    )
    if bad.returncode == 0:
        msg = "Expected non-zero exit code for invalid CLI flag"
        raise AssertionError(msg)

    return {
        "passed": True,
        "version_output": ver.stdout.strip(),
        "cold_start_ms": startup_ms,
        "readonly_zero_side_effects": True,
        "skills_found": [line for line in skills.stdout.splitlines() if len(line.strip()) > 0],
        "bad_flag_exit_code": bad.returncode,
        "conflict_flag_exit_code": conflict.returncode,
        "login_missing_extra_exit_codes": _check_provider_extras(env),
        "acp_missing_extra_exit_codes": _check_acp_entrypoints(env),
        "provider_without_acp_exit_code": _check_flag_requires_acp(env, "--provider", "claude"),
        "without_plugin_without_acp_exit_code": _check_flag_requires_acp(
            env, "--without-plugin", "subagents"
        ),
        "telemetry_missing_extra_exit_code": _check_telemetry_extra(env),
        "legacy_sessions_adopted_into": _check_legacy_sessions_adopted(env),
    }


def run_headless_cli_print_and_json(env: BuiltWheelEnv, _artifact_dir: Path) -> dict[str, Any]:
    client_ws = env.tmp_dir / "headless-ws"
    client_ws.mkdir(parents=True, exist_ok=True)
    clean = clean_env({"PY_HOME": str(env.tmp_dir / "headless-home")})
    with loopback_server(env, "headless") as srv:
        plain = subprocess.run(
            [str(env.py_bin), "-p", "TOOL_CHECK", "--connect", srv.url, "-w", str(client_ws)],
            cwd=env.tmp_dir,
            env=clean,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        if "TOOL_RESULT: hello.py prints 42." not in plain.stdout:
            msg = f"Unexpected headless print output: {plain.stdout!r}"
            raise AssertionError(msg)

        streamed = subprocess.run(
            [
                str(env.py_bin),
                "-p",
                "LONG_TURN_CHECK",
                "--json",
                "--connect",
                srv.url,
                "-w",
                str(client_ws),
            ],
            cwd=env.tmp_dir,
            env=clean,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        events = [json.loads(line) for line in streamed.stdout.splitlines() if line.strip()]
        types = [str(ev.get("type", "")) for ev in events]
        if "RUN_STARTED" not in types or "RUN_FINISHED" not in types:
            msg = f"Missing AG-UI lifecycle events in --json output: {types}"
            raise AssertionError(msg)
        tool_results = types.count("TOOL_CALL_RESULT")
        text = "".join(ev["delta"] for ev in events if ev["type"] == "TEXT_MESSAGE_CONTENT")
        if tool_results != 51 or text != "Long turn complete.":
            msg = f"Unexpected long turn: {tool_results} tool results, final text {text!r}"
            raise AssertionError(msg)
    redirect_driver = env.tmp_dir / "redirect_driver.py"
    shutil.copyfile(ROOT / "verification/live/redirect_driver.py", redirect_driver)
    redirect_root = env.tmp_dir / "redirect-check"
    redirect_run = subprocess.run(
        [
            str(env.venv_python),
            "-I",
            str(redirect_driver),
            str(env.py_bin),
            str(redirect_root),
        ],
        cwd=env.tmp_dir,
        env=clean_env({"PY_HOME": str(env.tmp_dir / "redirect-home")}),
        capture_output=True,
        text=True,
        check=True,
        timeout=45,
    )
    redirect_result = json.loads(redirect_run.stdout)
    return {
        "passed": True,
        "event_types": types,
        "tool_results": tool_results,
        "redirect_check": redirect_result,
    }


def run_connected_workspaces(env: BuiltWheelEnv, _artifact_dir: Path) -> dict[str, Any]:
    driver = env.tmp_dir / "connected.py"
    shutil.copyfile(ROOT / "scripts/connected.py", driver)
    result = subprocess.run(
        [str(env.venv_python), "-I", str(driver)],
        cwd=env.tmp_dir,
        env=clean_env({"PY_HOME": str(env.tmp_dir / "home")}),
        stdout=subprocess.PIPE,
        check=True,
        text=True,
        timeout=45,
    )
    return json.loads(result.stdout)


_TACHYON_RETRY_MARKERS = (
    "PermissionError",
    "Operation not permitted",
    "ptrace",
    "process_vm_readv",
    "Failed to attach",
    "Unable to attach",
    "Could not attach",
    "cannot attach",
)
_TACHYON_EXPECTED_TURNS = 12
_TACHYON_WORKLOAD_SCRIPT = """
import asyncio
import json
import os
from pathlib import Path
from ag_ui.core import EventType
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.protocol import RunRequest


async def run() -> None:
    ws = Path(os.environ["TACHYON_WS"])
    marker = Path(os.environ["TACHYON_MARKER"])
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "data.txt").write_text("line\\n" * 100, encoding="utf-8")

    async def stream_fn(messages, info):
        _ = info
        if len(messages) % 2 == 1 and len(messages) < 3:
            code = '{"code": "len(await read_file(path=\\'data.txt\\'))"}'
            yield {0: DeltaToolCall(name="run_code", json_args=code)}
            return
        yield "Profiled turn complete."

    settings = PySettings(workspace=ws, session_db=ws / ".py" / "prof.db")
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    finished = 0
    tool_results = 0
    def validate_tool_result(ev, idx: int) -> None:
        meta = ev.metadata if isinstance(ev.metadata, dict) else {}
        outcome = meta.get("py.tool_outcome")
        if outcome not in (None, "success"):
            raise RuntimeError(
                f"Tool error on turn {idx}: outcome={outcome!r}, content={ev.content!r}"
            )
        group = meta.get("py.code_group")
        calls = group.get("calls", []) if isinstance(group, dict) else []
        read_calls = [
            call
            for call in calls
            if isinstance(call, dict)
            and (call.get("toolName") or call.get("tool_name")) == "read_file"
            and call.get("status") == "finished"
            and not call.get("missing")
        ]
        if not read_calls:
            raise RuntimeError(f"Missing finished read_file call on turn {idx}: {meta!r}")
        try:
            char_count = int(str(ev.content).strip())
        except ValueError as exc:
            raise RuntimeError(
                f"Non-integer tool result on turn {idx}: {ev.content!r}"
            ) from exc
        if char_count < 500:
            raise RuntimeError(f"Unexpected char count on turn {idx}: {char_count}")

    async with runtime:
        for idx in range(12):
            req = RunRequest(thread_id=f"prof-{idx}", prompt="Count chars")
            turn_finished = False
            turn_tool_results = 0
            async for ev in runtime.run_stream(req):
                if ev.type == EventType.RUN_ERROR:
                    raise RuntimeError(f"Run error on turn {idx}: {ev}")
                if ev.type == EventType.TOOL_CALL_RESULT:
                    validate_tool_result(ev, idx)
                    turn_tool_results += 1
                    tool_results += 1
                if ev.type == EventType.RUN_FINISHED:
                    turn_finished = True
            if not turn_finished:
                raise RuntimeError(f"Missing RUN_FINISHED on turn {idx}")
            if turn_tool_results != 1:
                raise RuntimeError(
                    f"Expected 1 valid tool result on turn {idx}, got {turn_tool_results}"
                )
            finished += 1
    if finished != 12 or tool_results != 12:
        raise RuntimeError(f"Unexpected counts: finished={finished}, tool_results={tool_results}")
    marker.write_text(
        json.dumps({"turns": finished, "tool_results": tool_results}),
        encoding="utf-8",
    )


asyncio.run(run())
""".lstrip()


@dataclass(frozen=True, slots=True)
class _TachyonAttempt:
    index: int
    extra_args: tuple[str, ...]
    blocking: bool
    rate: str
    timeout: int


def _terminate_process_group(proc: subprocess.Popen[str]) -> tuple[str, str]:
    """Terminate the profiler and profiled workload process group cleanly and reap."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        return proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        return proc.communicate()


def _forward_stdio(stdout: str, stderr: str) -> None:
    if stdout:
        print(stdout, end="", flush=True)
    if stderr:
        print(stderr, file=sys.stderr, end="", flush=True)


def _valid_completion_marker(marker_path: Path) -> bool:
    if not marker_path.exists():
        return False
    try:
        data = json.loads(marker_path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return False
    return (
        isinstance(data, dict)
        and data.get("turns") == _TACHYON_EXPECTED_TURNS
        and data.get("tool_results") == _TACHYON_EXPECTED_TURNS
    )


def _invoke_tachyon(
    env: BuiltWheelEnv,
    workload: Path,
    flamegraph_path: Path,
    attempt: _TachyonAttempt,
) -> tuple[bool, str, bool]:
    """Run one isolated Tachyon attempt; returns (ok, detail, retryable)."""
    attempt_root = env.tmp_dir / f"prof-attempt-{attempt.index}"
    if attempt_root.exists():
        shutil.rmtree(attempt_root)
    marker_path = attempt_root / "completed.json"
    attempt_root.mkdir(parents=True, exist_ok=True)
    flamegraph_path.unlink(missing_ok=True)
    cmd = [
        str(env.venv_python),
        "-m",
        "profiling.sampling",
        "run",
        "--async-aware",
        *attempt.extra_args,
        "--flamegraph",
        "-o",
        str(flamegraph_path),
        str(workload),
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=env.tmp_dir,
        env=clean_env(
            {
                "PY_HOME": str(attempt_root / "home"),
                "TACHYON_WS": str(attempt_root / "ws"),
                "TACHYON_MARKER": str(marker_path),
            }
        ),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=attempt.timeout)
    except subprocess.TimeoutExpired:
        stdout, stderr = _terminate_process_group(proc)
        _forward_stdio(stdout, stderr)
        return False, f"timed out after {attempt.timeout}s ({' '.join(attempt.extra_args)})", True
    except BaseException:
        _terminate_process_group(proc)
        raise
    _forward_stdio(stdout, stderr)
    if proc.returncode == 0:
        if _valid_completion_marker(marker_path):
            return True, "", False
        output = (stderr or stdout).strip()
        suffix = f": {output}" if output else ""
        return False, f"exit 0 without completion marker{suffix}", False
    detail = f"exit {proc.returncode}: {(stderr or stdout).strip()}"
    retryable = any(marker in detail for marker in _TACHYON_RETRY_MARKERS)
    return False, detail, retryable


def _run_tachyon_sampler(
    env: BuiltWheelEnv, workload: Path, flamegraph_path: Path
) -> dict[str, Any]:
    """Run CPython 3.15 sampling profiler with --blocking for tear-free snapshots."""
    attempts = (
        _TachyonAttempt(1, ("--blocking", "-r", "500hz"), blocking=True, rate="500hz", timeout=25),
        _TachyonAttempt(2, ("--blocking", "-r", "200hz"), blocking=True, rate="200hz", timeout=25),
        _TachyonAttempt(3, ("-r", "500hz"), blocking=False, rate="500hz", timeout=60),
    )
    history: list[dict[str, Any]] = []
    last_error = ""
    for attempt in attempts:
        ok, detail, retryable = _invoke_tachyon(env, workload, flamegraph_path, attempt)
        history.append(
            {
                "attempt": attempt.index,
                "blocking": attempt.blocking,
                "rate": attempt.rate,
                "ok": ok,
                **({"error": detail} if detail else {}),
            }
        )
        if ok:
            if attempt.index > 1:
                print(
                    f"live  tachyon fallback succeeded on attempt {attempt.index} "
                    f"(blocking={attempt.blocking}, rate={attempt.rate})",
                    file=sys.stderr,
                    flush=True,
                )
            return {
                "blocking": attempt.blocking,
                "attempt": attempt.index,
                "rate": attempt.rate,
                "attempts": history,
            }
        last_error = detail
        if not retryable:
            break
        if attempt.index < len(attempts):
            print(
                f"live  tachyon attempt {attempt.index} "
                f"(blocking={attempt.blocking}, rate={attempt.rate}) failed: {detail}; retrying...",
                file=sys.stderr,
                flush=True,
            )
    msg = f"Tachyon profiler failed: {last_error}"
    raise RuntimeError(msg)


def run_tachyon_profile(env: BuiltWheelEnv, artifact_dir: Path) -> dict[str, Any]:
    workload = env.tmp_dir / "tachyon_workload.py"
    workload.write_text(_TACHYON_WORKLOAD_SCRIPT, encoding="utf-8")
    flamegraph_path = artifact_dir / "tachyon_flamegraph.html"
    sampler = _run_tachyon_sampler(env, workload, flamegraph_path)
    html = flamegraph_path.read_text(encoding="utf-8")
    if len(html.encode("utf-8")) < MIN_FLAMEGRAPH_BYTES or "py_agent" not in html:
        msg = "Tachyon flamegraph missing expected sampled py_agent frames"
        raise AssertionError(msg)
    return {
        "passed": True,
        **sampler,
        "flamegraph_file": flamegraph_path.name,
        "bytes": len(html.encode("utf-8")),
        "sha256": sha256_file(flamegraph_path),
    }


def run_session_recall(env: BuiltWheelEnv, artifact_dir: Path) -> dict[str, Any]:
    """Keep ACP dependencies separate from the base wheel smoke test."""
    _ = artifact_dir
    workspace = env.tmp_dir / "recall-ws"
    workspace.mkdir()
    python = env.tmp_dir / "recall-venv" / "bin" / "python"
    requirements = env.tmp_dir / "recall-locked.txt"
    subprocess.run(
        [
            "uv",
            "export",
            "--locked",
            "--no-dev",
            "--extra",
            "acp",
            "--no-emit-project",
            "--format",
            "requirements.txt",
            "--output-file",
            str(requirements),
        ],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    install = ["uv", "pip", "install", "--python", str(python)]
    for cmd in (
        ["uv", "venv", "--python", "3.15", str(python.parent.parent)],
        [*install, "--require-hashes", "-r", str(requirements)],
        [*install, "--no-deps", str(env.wheel_path)],
    ):
        subprocess.run(cmd, cwd=env.tmp_dir, check=True, capture_output=True)
    proof = subprocess.run(
        [str(python), "-I", str(Path(__file__).with_name("recall_driver.py").resolve())],
        cwd=workspace,
        env=clean_env({"PY_HOME": str(env.tmp_dir / "recall-home")}),
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        timeout=60,
    )
    return json.loads(proof.stdout)
