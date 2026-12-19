"""Live verification harness: locked wheel, tmux PTY TUI, Textual SVGs, and Python 3.15 Tachyon."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
FEATURE_MAP_PATH = ROOT / "verification" / "feature_map.yaml"
LOCK_PATH = ROOT / "uv.lock"
ARTIFACTS_ROOT = ROOT / "artifacts" / "live"

EXPECTED_FLOW_IDS: frozenset[str] = frozenset(
    {
        "built_wheel_cli_smoke",
        "connected_workspaces",
        "tmux_tui_pty_live",
        "tui_svg_screenshots",
        "live_tachyon_profile",
    }
)
REQUIRED_FLOW_KEYS: frozenset[str] = frozenset({"id", "kind", "entrypoint", "description", "proof"})
STRIPPED_ENV_PREFIXES = ("PY_", "OTEL_", "LOGFIRE_")
MIN_FLAMEGRAPH_BYTES = 100
MAX_COLD_START_MS = 1000.0
TMUX_POLL_TIMEOUT_SECONDS = 12.0


@dataclass(frozen=True, slots=True)
class BuiltWheelEnv:
    """Isolated venv outside the checkout containing the built wheel and locked deps."""

    tmp_dir: Path
    venv_dir: Path
    venv_python: Path
    py_bin: Path
    wheel_path: Path
    wheel_sha256: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        key: value for key, value in os.environ.items() if not key.startswith(STRIPPED_ENV_PREFIXES)
    }
    env["PYDANTIC_AI_NO_BANNER"] = "1"
    if extra is not None:
        env.update(extra)
    return env


def _git_head_sha() -> str:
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


def _load_feature_map() -> list[dict[str, Any]]:
    raw = yaml.safe_load(FEATURE_MAP_PATH.read_text(encoding="utf-8"))
    flows = raw.get("flows", [])
    if not isinstance(flows, list):
        msg = "feature_map.yaml 'flows' must be a list."
        raise TypeError(msg)
    found_ids: set[str] = set()
    for flow in flows:
        missing = REQUIRED_FLOW_KEYS - set(flow.keys())
        if len(missing) > 0:
            msg = f"Flow {flow.get('id')} missing keys: {sorted(missing)}"
            raise ValueError(msg)
        found_ids.add(str(flow["id"]))
    if found_ids != EXPECTED_FLOW_IDS:
        msg = f"Feature map flow IDs {sorted(found_ids)} != expected {sorted(EXPECTED_FLOW_IDS)}"
        raise ValueError(msg)
    return flows


def _build_isolated_wheel_env(tmp_dir: Path) -> BuiltWheelEnv:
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
        wheel_sha256=_sha256_file(wheel_path),
    )


def _run_cli_smoke(env: BuiltWheelEnv) -> dict[str, Any]:
    clean = _clean_env()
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
    }


def _wait_for_pane_text(session: str, expected: str) -> str:
    deadline = time.monotonic() + TMUX_POLL_TIMEOUT_SECONDS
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


def _connected(env: BuiltWheelEnv) -> dict[str, Any]:
    driver = env.tmp_dir / "connected.py"
    shutil.copyfile(ROOT / "scripts/connected.py", driver)
    result = subprocess.run(
        [str(env.venv_python), "-I", str(driver)],
        cwd=env.tmp_dir,
        env=_clean_env({"PY_HOME": str(env.tmp_dir / "home"), "PY_OFFLINE_MODELS": "1"}),
        stdout=subprocess.PIPE,
        check=True,
        text=True,
        timeout=45,
    )
    return json.loads(result.stdout)


def _report_checks(flows: dict[str, Any]) -> None:
    if set(flows) != EXPECTED_FLOW_IDS or not all(v.get("passed") is True for v in flows.values()):
        msg = "Missing or unsuccessful live flow"
        raise ValueError(msg)
    if (folder := os.environ.get("SLOP_GUARD_EVIDENCE")) is not None:
        suite = ET.Element("testsuite", name="live", tests=str(len(flows)))
        for name in flows:
            ET.SubElement(suite, "testcase", name=name)
        ET.ElementTree(suite).write(Path(folder) / "checks.xml", encoding="utf-8")


def _run_tmux_tui_live(env: BuiltWheelEnv, artifact_dir: Path) -> dict[str, Any]:
    if shutil.which("tmux") is None:
        msg = "tmux is required for live PTY TUI verification"
        raise RuntimeError(msg)

    session = f"py-live-{os.getpid()}-{int(time.time())}"
    workspace = env.tmp_dir / "tmux-ws"
    workspace.mkdir(parents=True, exist_ok=True)
    db_path = env.tmp_dir / "tmux-sessions.db"
    marker = f"PY_EXIT_{os.getpid()}"
    launch_cmd = (
        f"env -u PY_MODEL -u PY_TELEMETRY_ENABLED PYDANTIC_AI_NO_BANNER=1 "
        f"PY_SESSION_DB={shlex.quote(str(db_path))} "
        f"{shlex.quote(str(env.py_bin))} -w {shlex.quote(str(workspace))}; "
        f"printf '{marker}:%s\\n' $?"
    )

    captures: list[str] = []
    try:
        subprocess.run(
            ["tmux", "new-session", "-d", "-s", session, "-x", "120", "-y", "40", launch_cmd],
            check=True,
            capture_output=True,
            text=True,
        )
        pane_initial = _wait_for_pane_text(session, "workspace:")
        captures.append("=== INITIAL (120x40) ===\n" + pane_initial)

        subprocess.run(
            ["tmux", "resize-window", "-t", session, "-x", "90", "-y", "30"],
            check=True,
            capture_output=True,
            text=True,
        )
        time.sleep(0.3)

        subprocess.run(["tmux", "send-keys", "-t", session, "/help", "Enter"], check=True)
        pane_help = _wait_for_pane_text(session, "/sessions")
        captures.append("=== AFTER RESIZE (90x30) + /help ===\n" + pane_help)

        subprocess.run(["tmux", "send-keys", "-t", session, "/model", "Enter"], check=True)
        pane_model = _wait_for_pane_text(session, "Select Model")
        captures.append("=== AFTER /model ===\n" + pane_model)
        subprocess.run(["tmux", "send-keys", "-t", session, "Escape"], check=True)
        time.sleep(0.2)

        subprocess.run(
            ["tmux", "resize-window", "-t", session, "-x", "60", "-y", "18"],
            check=True,
            capture_output=True,
            text=True,
        )
        time.sleep(0.3)
        pane_compact = _wait_for_pane_text(session, "idle")
        captures.append("=== AFTER COMPACT RESIZE (60x18) ===\n" + pane_compact)

        subprocess.run(["tmux", "send-keys", "-t", session, "/quit", "Enter"], check=True)
        deadline = time.monotonic() + TMUX_POLL_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            probe = subprocess.run(
                ["tmux", "has-session", "-t", session],
                capture_output=True,
                check=False,
            )
            if probe.returncode != 0:
                break
            time.sleep(0.15)
        else:
            msg = "TUI did not exit cleanly after /quit"
            raise TimeoutError(msg)
    finally:
        subprocess.run(
            ["tmux", "kill-session", "-t", session],
            capture_output=True,
            check=False,
        )

    final_probe = subprocess.run(
        ["tmux", "has-session", "-t", session],
        capture_output=True,
        check=False,
    )
    if final_probe.returncode == 0:
        msg = f"Leftover tmux session still alive: {session}"
        raise RuntimeError(msg)

    capture_path = artifact_dir / "tmux_tui.txt"
    capture_path.write_text("\n\n".join(captures) + "\n", encoding="utf-8")
    return {
        "passed": True,
        "capture_file": capture_path.name,
        "capture_sha256": _sha256_file(capture_path),
        "session_cleaned": True,
    }


def _run_tui_svg_captures(env: BuiltWheelEnv, artifact_dir: Path) -> dict[str, Any]:
    driver = env.tmp_dir / "svg_driver.py"
    driver.write_text(
        "\n".join(
            [
                "import asyncio",
                "from pathlib import Path",
                "from pydantic_ai.models.function import DeltaToolCall, FunctionModel",
                "from py_agent.config import PySettings",
                "from py_agent.core.session import LocalRuntime",
                "from py_agent.interfaces.tui import PyApp",
                "from py_agent.interfaces.tui.widgets import Composer",
                "",
                "async def run() -> None:",
                f"    out_dir = Path({str(artifact_dir)!r})",
                f"    ws = Path({str(env.tmp_dir / 'svg-ws')!r})",
                "    ws.mkdir(parents=True, exist_ok=True)",
                "    (ws / 'hello.py').write_text('print(42)\\n', encoding='utf-8')",
                "    async def stream_fn(messages, info):",
                "        if len(messages) == 1:",
                "            code = '{\"code\": \"await read_file(path=\\'hello.py\\')\"}'",
                "            yield {0: DeltaToolCall(name='run_code', json_args=code)}",
                "            return",
                "        yield 'Read `hello.py`: prints `42`.'",
                "    settings = PySettings(workspace=ws, session_db=ws / '.py' / 'svg.db')",
                "    for label, size in (('compact', (80, 24)), ('wide', (120, 40))):",
                "        model = FunctionModel(stream_function=stream_fn)",
                "        runtime = LocalRuntime(settings, model=model)",
                "        app = PyApp(runtime, settings)",
                "        async with app.run_test(size=size) as pilot:",
                "            composer = app.query_one('#composer', Composer)",
                "            composer.load_text('Inspect hello.py')",
                "            await pilot.press('enter')",
                "            await pilot.pause()",
                "            if app._active_task is not None:",
                "                await app._active_task",
                "            await pilot.pause()",
                "            svg = app.export_screenshot(title=f'Py ({size[0]}x{size[1]})')",
                "            (out_dir / f'tui_{label}.svg').write_text(svg, encoding='utf-8')",
                "",
                "asyncio.run(run())",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        [str(env.venv_python), str(driver)],
        cwd=env.tmp_dir,
        env=_clean_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    artifacts: dict[str, dict[str, Any]] = {}
    for label in ("compact", "wide"):
        svg_path = artifact_dir / f"tui_{label}.svg"
        text = svg_path.read_text(encoding="utf-8")
        if "<svg" not in text or "codemode" not in text:
            msg = f"Invalid or incomplete SVG screenshot: {svg_path}"
            raise AssertionError(msg)
        artifacts[label] = {
            "file": svg_path.name,
            "bytes": len(text.encode("utf-8")),
            "sha256": _sha256_file(svg_path),
        }
    return {"passed": True, "svgs": artifacts}


def _run_tachyon_profile(env: BuiltWheelEnv, artifact_dir: Path) -> dict[str, Any]:
    workload = env.tmp_dir / "tachyon_workload.py"
    workload.write_text(
        "\n".join(
            [
                "import asyncio",
                "from pathlib import Path",
                "from pydantic_ai.models.function import DeltaToolCall, FunctionModel",
                "from py_agent.config import PySettings",
                "from py_agent.core.session import LocalRuntime",
                "from py_agent.protocol import RunRequest",
                "",
                "async def run() -> None:",
                f"    ws = Path({str(env.tmp_dir / 'prof-ws')!r})",
                "    ws.mkdir(parents=True, exist_ok=True)",
                "    (ws / 'data.txt').write_text('line\\n' * 100, encoding='utf-8')",
                "    async def stream_fn(messages, info):",
                "        if len(messages) % 2 == 1 and len(messages) < 3:",
                "            code = '{\"code\": \"len(await read_file(path=\\'data.txt\\'))\"}'",
                "            yield {0: DeltaToolCall(name='run_code', json_args=code)}",
                "            return",
                "        yield 'Profiled turn complete.'",
                "    settings = PySettings(workspace=ws, session_db=ws / '.py' / 'prof.db')",
                "    model = FunctionModel(stream_function=stream_fn)",
                "    runtime = LocalRuntime(settings, model=model)",
                "    async with runtime:",
                "        for idx in range(12):",
                "            req = RunRequest(thread_id=f'prof-{idx}', prompt='Count chars')",
                "            async for _ in runtime.run_stream(req):",
                "                pass",
                "",
                "asyncio.run(run())",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    flamegraph_path = artifact_dir / "tachyon_flamegraph.html"
    subprocess.run(
        [
            str(env.venv_python),
            "-m",
            "profiling.sampling",
            "run",
            "--async-aware",
            "-r",
            "2khz",
            "--flamegraph",
            "-o",
            str(flamegraph_path),
            str(workload),
        ],
        cwd=env.tmp_dir,
        env=_clean_env({"PY_HOME": str(env.tmp_dir / "profile-home"), "PY_OFFLINE_MODELS": "1"}),
        check=True,
        timeout=60,
    )
    html = flamegraph_path.read_text(encoding="utf-8")
    if len(html.encode("utf-8")) < MIN_FLAMEGRAPH_BYTES or "py_agent" not in html:
        msg = "Tachyon flamegraph missing expected sampled py_agent frames"
        raise AssertionError(msg)
    return {
        "passed": True,
        "flamegraph_file": flamegraph_path.name,
        "bytes": len(html.encode("utf-8")),
        "sha256": _sha256_file(flamegraph_path),
    }


def _write_summary(report: dict[str, Any], artifact_dir: Path) -> None:
    lines = [
        f"# Live Verification Summary ({report['run_id']})",
        "",
        f"- **Status:** {'PASSED' if report['passed'] else 'FAILED'}",
        f"- **Commit:** `{report['git_sha']}`",
        f"- **Python:** `{report['python_version']}`",
        f"- **uv.lock SHA-256:** `{report['uv_lock_sha256']}`",
        f"- **Wheel SHA-256:** `{report.get('wheel_sha256', 'n/a')}`",
        "",
        "## Flows",
        "",
    ]
    for flow_id, details in report["flows"].items():
        status = "PASS" if details.get("passed") else "FAIL"
        lines.append(f"- `{flow_id}`: **{status}**")
    (artifact_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    """Run all mapped live verification flows and emit a provenance-stamped proof bundle."""
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    artifact_dir = ARTIFACTS_ROOT / run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "run_id": run_id,
        "git_sha": _git_head_sha(),
        "python_version": platform.python_version(),
        "uv_lock_sha256": _sha256_file(LOCK_PATH),
        "flows": {},
        "passed": False,
    }

    try:
        _load_feature_map()
        with tempfile.TemporaryDirectory(prefix="py-live-verify-") as raw_tmp:
            wheel_env = _build_isolated_wheel_env(Path(raw_tmp))
            report["wheel_sha256"] = wheel_env.wheel_sha256
            report["flows"]["built_wheel_cli_smoke"] = _run_cli_smoke(wheel_env)
            report["flows"]["connected_workspaces"] = _connected(wheel_env)
            report["flows"]["tmux_tui_pty_live"] = _run_tmux_tui_live(wheel_env, artifact_dir)
            report["flows"]["tui_svg_screenshots"] = _run_tui_svg_captures(wheel_env, artifact_dir)
            report["flows"]["live_tachyon_profile"] = _run_tachyon_profile(wheel_env, artifact_dir)
        _report_checks(report["flows"])
        report["passed"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        (artifact_dir / "report.json").write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )
        _write_summary(report, artifact_dir)
        print(f"Live proof bundle written to: {artifact_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
