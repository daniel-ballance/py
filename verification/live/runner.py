"""Registry, policy parity validation, execution, and JUnit checks.xml emission."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import tomllib
import traceback
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import yaml

from verification.live.cli_flows import (
    run_cli_smoke,
    run_connected_workspaces,
    run_headless_cli_print_and_json,
    run_session_recall,
    run_tachyon_profile,
)
from verification.live.diff_review_flows import run_tmux_diff_review
from verification.live.env import (
    ROOT,
    BuiltWheelEnv,
    build_isolated_wheel_env,
    clean_env,
    git_head_sha,
    sha256_file,
)
from verification.live.tui_pty_flows import (
    run_tmux_boot_resize_quit,
    run_tmux_composer_slash_and_at_files,
    run_tmux_modals_model_session_tree,
    run_tmux_turn_stream_and_tools,
)
from verification.live.tui_visual_flows import (
    run_tui_approvals_questions_and_cancel,
    run_tui_svg_state_gallery,
)

FlowFn = Callable[[BuiltWheelEnv, Path], dict[str, Any]]

FEATURE_MAP_PATH = ROOT / "verification" / "feature_map.yaml"
PYPROJECT_PATH = ROOT / "pyproject.toml"
LOCK_PATH = ROOT / "uv.lock"
ARTIFACTS_ROOT = ROOT / "artifacts" / "live"
REQUIRED_FLOW_KEYS: frozenset[str] = frozenset({"id", "kind", "entrypoint", "description", "proof"})


def run_tui_session_writer_fork(env: BuiltWheelEnv, _artifact_dir: Path) -> dict[str, Any]:
    workspace = env.tmp_dir / "writer-fork-ws"
    workspace.mkdir(exist_ok=True)
    result = subprocess.run(
        [
            str(env.venv_python),
            "-I",
            str(Path(__file__).with_name("writer_driver.py").resolve()),
        ],
        cwd=workspace,
        env=clean_env(
            {"PY_HOME": str(env.tmp_dir / "writer-fork-home"), "PYDANTIC_AI_NO_BANNER": "1"}
        ),
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode != 0:
        msg = f"writer_driver failed ({result.returncode}): {result.stderr}"
        raise RuntimeError(msg)
    return json.loads(result.stdout)


FLOW_REGISTRY: dict[str, FlowFn] = {
    "built_wheel_cli_smoke": run_cli_smoke,
    "headless_cli_print_and_json": run_headless_cli_print_and_json,
    "connected_workspaces": run_connected_workspaces,
    "session_recall": run_session_recall,
    "tui_pty_boot_resize_quit": run_tmux_boot_resize_quit,
    "tui_pty_turn_stream_and_tools": run_tmux_turn_stream_and_tools,
    "tui_pty_composer_slash_and_at_files": run_tmux_composer_slash_and_at_files,
    "tui_pty_modals_model_session_tree": run_tmux_modals_model_session_tree,
    "tui_pty_diff_review": run_tmux_diff_review,
    "tui_approvals_questions_and_cancel": run_tui_approvals_questions_and_cancel,
    "tui_svg_state_gallery": run_tui_svg_state_gallery,
    "tui_session_writer_fork": run_tui_session_writer_fork,
    "live_tachyon_profile": run_tachyon_profile,
}


def validate_feature_map() -> list[dict[str, Any]]:
    """Verify feature_map.yaml, FLOW_REGISTRY, and pyproject.toml checks stay in 1-to-1 sync."""
    raw = yaml.safe_load(FEATURE_MAP_PATH.read_text(encoding="utf-8"))
    flows = raw.get("flows", [])
    if not isinstance(flows, list):
        msg = "feature_map.yaml 'flows' must be a list."
        raise TypeError(msg)
    found_ids: set[str] = set()
    for flow in flows:
        missing = REQUIRED_FLOW_KEYS - set(flow.keys())
        if missing:
            msg = f"Flow {flow.get('id')} missing keys: {sorted(missing)}"
            raise ValueError(msg)
        found_ids.add(str(flow["id"]))
    expected = set(FLOW_REGISTRY)
    if found_ids != expected:
        msg = f"Feature map flow IDs {sorted(found_ids)} != registered {sorted(expected)}"
        raise ValueError(msg)
    policy = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))["tool"][
        "slop-guard-verification"
    ]
    declared_checks = {
        check for area in policy.get("areas", []) for check in area.get("checks", [])
    }
    if declared_checks != expected:
        msg = f"pyproject.toml checks {sorted(declared_checks)} != registered {sorted(expected)}"
        raise ValueError(msg)
    return flows


def select_flow_ids(*, requested: list[str], planned: bool) -> list[str]:
    if requested:
        names = [item.strip() for raw in requested for item in raw.split(",") if item.strip()]
    elif planned and (raw_plan := os.environ.get("SLOP_GUARD_PLAN")) is not None:
        names = list(json.loads(raw_plan).get("checks", []))
    else:
        return list(FLOW_REGISTRY)
    unknown = [name for name in names if name not in FLOW_REGISTRY]
    if unknown:
        msg = f"Unknown live flow ID(s): {unknown}. Valid: {sorted(FLOW_REGISTRY)}"
        raise ValueError(msg)
    return list(dict.fromkeys(names))


def emit_checks_xml(flows: dict[str, Any], expected: list[str]) -> None:
    if set(flows) != set(expected) or not all(v.get("passed") is True for v in flows.values()):
        msg = "Missing or unsuccessful live flow"
        raise ValueError(msg)
    if (folder := os.environ.get("SLOP_GUARD_EVIDENCE")) is not None and expected:
        suite = ET.Element("testsuite", name="live", tests=str(len(expected)))
        for name in expected:
            ET.SubElement(suite, "testcase", name=name)
        ET.ElementTree(suite).write(Path(folder) / "checks.xml", encoding="utf-8")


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


class _FlowFailureCollector:
    """Record flow exceptions and tracebacks so every selected flow runs before raising."""

    def __init__(
        self,
        flow_id: str,
        report: dict[str, Any],
        failures: list[tuple[str, Exception]],
    ) -> None:
        self._flow_id = flow_id
        self._report = report
        self._failures = failures
        self.failed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        if exc is None or not isinstance(exc, Exception):
            return False
        self.failed = True
        formatted = "".join(traceback.format_exception(exc_type, exc, tb))
        self._report["flows"][self._flow_id] = {
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": formatted,
        }
        self._failures.append((self._flow_id, exc))
        print(f"live  FAIL {self._flow_id}: {type(exc).__name__}: {exc}", flush=True)
        print(formatted, file=sys.stderr, end="", flush=True)
        return True


def _execute_selected_flows(
    selected: list[str],
    wheel_env: BuiltWheelEnv,
    artifact_dir: Path,
    report: dict[str, Any],
) -> None:
    failures: list[tuple[str, Exception]] = []
    for flow_id in selected:
        print(f"live  running {flow_id}...", flush=True)
        with _FlowFailureCollector(flow_id, report, failures) as collector:
            report["flows"][flow_id] = FLOW_REGISTRY[flow_id](wheel_env, artifact_dir)
        if not collector.failed:
            print(f"live  PASS {flow_id}", flush=True)
    if failures:
        flow_ids = ", ".join(flow_id for flow_id, _ in failures)
        msg = f"Live verification failed for flow(s): {flow_ids}"
        raise ExceptionGroup(msg, [exc for _, exc in failures])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run built-wheel live verification flows.")
    parser.add_argument("--flow", action="append", default=[], help="Flow ID(s) to run.")
    parser.add_argument("--planned", action="store_true", help="Run flows from SLOP_GUARD_PLAN.")
    parser.add_argument("--list", action="store_true", help="List available flow IDs and exit.")
    args = parser.parse_args(argv)
    validate_feature_map()
    if args.list:
        for flow_id in FLOW_REGISTRY:
            print(flow_id)
        return 0

    selected = select_flow_ids(requested=args.flow, planned=args.planned)
    if not selected:
        return 0

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    artifact_dir = ARTIFACTS_ROOT / run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "run_id": run_id,
        "git_sha": git_head_sha(),
        "python_version": platform.python_version(),
        "uv_lock_sha256": sha256_file(LOCK_PATH),
        "selected": selected,
        "flows": {},
        "passed": False,
    }
    try:
        with tempfile.TemporaryDirectory(prefix="py-live-verify-") as raw_tmp:
            wheel_env = build_isolated_wheel_env(Path(raw_tmp))
            report["wheel_sha256"] = wheel_env.wheel_sha256
            _execute_selected_flows(selected, wheel_env, artifact_dir, report)
        emit_checks_xml(report["flows"], selected)
        report["passed"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        (artifact_dir / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        _write_summary(report, artifact_dir)
        print(f"Live proof bundle written to: {artifact_dir}")
    return 0
