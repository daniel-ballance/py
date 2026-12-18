"""Unified verification runner delegating structural and JUnit gates to isolated slop-guard."""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SLOP_GUARD = str(Path.home() / "Code" / "slop-guard")
SLOP_GUARD_FROM = os.environ.get("SLOP_GUARD_FROM", DEFAULT_SLOP_GUARD)
MIN_TIER2_TESTS = "50"
TIER_FAST = 1
TIER_PR = 2


def _run(cmd: list[str], *, cwd: Path = ROOT, env: dict[str, str] | None = None) -> None:
    print(f"+ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _slop_guard_cmd(*extra_args: str) -> list[str]:
    return [
        "uv",
        "run",
        "--project",
        SLOP_GUARD_FROM,
        "slop-guard",
        *extra_args,
    ]


def _test_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    return env


def run_live() -> None:
    """Live gate: locked built wheel + tmux PTY TUI + SVG captures + Python 3.15 Tachyon."""
    _run(["uv", "run", "--locked", "python", "scripts/verify_live.py"])


def run_tier_1() -> None:
    """Fast inner loop: autofix + static + isolated slop-guard + unit tests."""
    _run(["uv", "run", "--locked", "ruff", "check", "--fix", "."])
    _run(["uv", "run", "--locked", "ruff", "format", "."])
    _run(["uv", "run", "--locked", "ty", "check"])
    _run(["uv", "run", "--locked", "tach", "check"])
    _run(["uv", "run", "--locked", "tach", "check-external"])
    _run(["uv", "run", "--locked", "ast-grep", "scan"])
    _run(["uv", "run", "--locked", "rumdl", "check", "README.md", "AGENTS.md"])
    _run(_slop_guard_cmd("check", str(ROOT)))
    _run(
        [
            "uv",
            "run",
            "--locked",
            "pytest",
            "tests/test_config.py",
            "tests/test_plugins.py",
            "tests/test_bootstrap.py",
            "tests/test_cli.py",
        ],
        env=_test_env(),
    )


def run_tier_2() -> None:
    """PR merge gate: strict static + drift sync + coverage + JUnit zero-skip + live harness."""
    _run(["uv", "run", "--locked", "ruff", "check", "."])
    _run(["uv", "run", "--locked", "ruff", "format", "--check", "."])
    _run(["uv", "run", "--locked", "ty", "check"])
    _run(["uv", "run", "--locked", "tach", "check"])
    _run(["uv", "run", "--locked", "tach", "check-external"])
    _run(["uv", "run", "--locked", "ast-grep", "scan"])
    _run(["uv", "run", "--locked", "ast-grep", "test"])
    _run(["uv", "run", "--locked", "rumdl", "check", "README.md", "AGENTS.md"])
    _run(["uv", "run", "--locked", "python", "verification/check_sync.py"])
    _run(
        [
            "uv",
            "run",
            "--locked",
            "vulture",
            "src",
            "--min-confidence",
            "85",
            "--ignore-names",
            "cls",
        ]
    )
    with tempfile.TemporaryDirectory(prefix="py-junit-") as tmp_dir:
        junit_xml = Path(tmp_dir) / "junit.xml"
        _run(
            [
                "uv",
                "run",
                "--locked",
                "pytest",
                "tests",
                "--hypothesis-profile=ci",
                "--timeout=120",
                "--cov=py_agent",
                "--cov-fail-under=85",
                f"--junitxml={junit_xml}",
            ],
            env=_test_env(),
        )
        _run(
            _slop_guard_cmd(
                "check",
                str(ROOT),
                "--junit",
                str(junit_xml),
                "--min-tests",
                MIN_TIER2_TESTS,
            )
        )
    run_live()


def run_formal() -> None:
    """Opt-in formal verification gate: manifest drift sync, formal ty, TLA+, Z3, CrossHair."""
    _run(["uv", "run", "--locked", "python", "verification/check_sync.py"])
    _run(["uv", "run", "--locked", "--group", "formal", "ty", "check", "verification/proofs"])
    _run(["uv", "run", "--locked", "python", "verification/run_tla.py"])
    _run(
        ["uv", "run", "--locked", "--group", "formal", "pytest", "verification/proofs/"],
        env=_test_env(),
    )
    _run(
        [
            "uv",
            "run",
            "--locked",
            "--group",
            "formal",
            "pytest",
            "tests/properties/test_lifecycle_properties.py",
            "-k",
            "usage",
            "--hypothesis-profile=crosshair",
            "--timeout=120",
        ],
        env=_test_env(),
    )


def main() -> int:
    """Dispatch the requested verification tier or gate."""
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tier", type=int, choices=(1, 2), default=None)
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--formal", action="store_true")
    args = parser.parse_args()
    if args.live:
        run_live()
        return 0
    if args.formal:
        run_formal()
        return 0
    selected = TIER_FAST if args.tier is None else args.tier
    if selected == TIER_FAST:
        run_tier_1()
    else:
        run_tier_2()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
