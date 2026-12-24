"""Unified verification runner delegating structural and JUnit gates to isolated slop-guard."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["slop-guard-verification"]
UV = ["uv", "run", "--locked"]
GUARD = [*UV, "python", "scripts/guard.py"]
TIER_FAST = 1
TIER_PR = 2


def _run(cmd: list[str], *, cwd: Path = ROOT, env: dict[str, str] | None = None) -> None:
    print(f"+ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _test_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    env.pop("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", None)
    env.pop("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", None)
    env["PY_OFFLINE_MODELS"] = "1"
    return env


def run_live(*, planned: bool = False) -> None:
    """Live gate: locked built wheel + tmux PTY TUI + SVG gallery + Python 3.15 Tachyon."""
    cmd = ["uv", "run", "--locked", "python", "scripts/verify_live.py"]
    if planned:
        cmd.append("--planned")
    _run(cmd)


def reviewed_policy() -> bool:
    """Only a base that already contains a runner can authorize the evidence workflow."""
    base = os.environ.get("SLOP_GUARD_BASE", "main")
    raw = subprocess.check_output(["git", "show", f"{base}:pyproject.toml"], cwd=ROOT)
    tools = tomllib.loads(raw.decode())["tool"]
    return "slop-guard-verification" in tools or "verification" in tools.get("slop-guard", {})


def run_tier_1() -> None:
    """Fast inner loop: autofix + static + isolated slop-guard + unit tests."""
    _run(["uv", "run", "--locked", "ruff", "check", "--fix", "."])
    _run(["uv", "run", "--locked", "ruff", "format", "."])
    _run(["uv", "run", "--locked", "ty", "check"])
    _run(["uv", "run", "--locked", "tach", "check"])
    _run(["uv", "run", "--locked", "tach", "check-external"])
    _run(["uv", "run", "--locked", "ast-grep", "scan"])
    _run(["uv", "run", "--locked", "rumdl", "check", "README.md", "AGENTS.md"])
    _run([*GUARD, "inventory"])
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
            "tests/test_decisions.py",
            "tests/test_session_resume.py",
        ],
        env=_test_env(),
    )


def run_tier_2(folder: Path, *, branches: bool = False, live: bool = True) -> None:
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
    _run(
        [
            *UV,
            "pytest",
            "tests",
            "--hypothesis-profile=ci",
            "--timeout=120",
            "--cov=py_agent",
            "--cov=examples/py-project-info/src",
            "--cov-fail-under=85",
            "--cov-report=term",
            *(["--cov-branch"] if branches else []),
            f"--cov-report=lcov:{folder}/coverage.info",
            f"--junitxml={folder}/junit.xml",
        ],
        env=_test_env(),
    )
    _run(
        [
            *GUARD,
            "inventory",
            "--junit",
            str(folder / "junit.xml"),
            "--min-tests",
            str(POLICY["min_tests"]),
        ]
    )
    _run([*UV, "python", "scripts/check_floors.py"])
    if live:
        run_live()


def conformance(folder: Path, *, formal: bool = False) -> None:
    report = str(folder / "conformance.json")
    _run(
        [
            *UV,
            "python",
            "-m",
            "verification.conformance",
            "--report",
            report,
            *(["--formal"] if formal else []),
        ]
    )
    _run([*GUARD, "inventory", "--conformance-report", report])


def mutation(folder: Path) -> None:
    report = str(folder / "mutation.txt")
    _run([*UV, "--group", "mutation", "python", "scripts/mutate.py", report], env=_test_env())
    _run(
        [
            *GUARD,
            "inventory",
            "--mutmut-results",
            report,
            "--mutmut-min-score",
            str(POLICY["mutation_score"]),
        ]
    )


def run_formal(folder: Path) -> None:
    """Opt-in formal verification gate: manifest drift sync, formal ty, TLA+, Z3, CrossHair."""
    _run(["uv", "run", "--locked", "python", "verification/check_sync.py"])
    _run(["uv", "run", "--locked", "--group", "formal", "ty", "check", "verification/proofs"])
    conformance(folder, formal=True)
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


def run_planned() -> None:
    plan = json.loads(os.environ["SLOP_GUARD_PLAN"])
    folder = Path(os.environ["SLOP_GUARD_EVIDENCE"])
    run_tier_2(folder, branches="branches" in plan["gates"], live=False)
    if plan["checks"]:
        run_live(planned=True)
    conformance(folder)
    if "mutation" in plan["gates"]:
        mutation(folder)
    if plan["regressions"]:
        cases = [arg for name, text in plan["regressions"] for arg in ("--case", name, text)]
        _run(
            [
                *UV,
                "python",
                "scripts/regression.py",
                "--base",
                plan["base_sha"],
                *cases,
                "--report",
                str(folder / "regressions.json"),
            ],
            env=_test_env(),
        )


def verify_change(*, full: bool) -> None:
    """Keep the full local suite even when the diff only touches documentation."""
    options = ["--full"] if full else []
    result = subprocess.run(
        [*GUARD, "plan", "--json", *options], stdout=subprocess.PIPE, check=False, cwd=ROOT
    )
    if result.returncode:
        print(result.stdout.decode())
        result.check_returncode()
    plan = json.loads(result.stdout)["plan"]
    if not plan["reports"] and not plan["areas"]:
        with tempfile.TemporaryDirectory() as tmp:
            run_tier_2(Path(tmp))
            conformance(Path(tmp))
        return
    _run([*GUARD, "verify", *options])
    _run([*GUARD, "evidence", *options])


def main() -> int:
    """Dispatch the requested verification tier or gate."""
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tier", type=int, choices=(1, 2, 3), default=TIER_FAST)
    mode.add_argument("--live", action="store_true")
    mode.add_argument(
        "--providers",
        nargs="*",
        metavar="PROVIDER[:MODEL]",
        help="Use real subscription quota for the named providers or all signed-in providers.",
    )
    mode.add_argument("--formal", action="store_true")
    mode.add_argument("--planned", action="store_true")
    mode.add_argument("--mutation", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="py-reports-") as raw:
        folder = Path(raw)
        if args.providers is not None:
            return subprocess.run(
                [
                    *UV,
                    "--extra",
                    "subscriptions",
                    "--extra",
                    "web",
                    "python",
                    "scripts/verify_providers.py",
                    *args.providers,
                ],
                cwd=ROOT,
                check=False,
            ).returncode
        if args.live:
            run_live()
        elif args.mutation:
            mutation(folder)
        elif args.formal:
            run_formal(folder)
        elif args.planned:
            run_planned()
        elif args.tier == TIER_FAST:
            run_tier_1()
            _run([*GUARD, "plan" if reviewed_policy() else "check"])
        elif reviewed_policy():
            verify_change(full=args.tier != TIER_PR)
            if args.tier != TIER_PR:
                run_formal(folder)
        else:
            run_tier_2(folder)
            if args.tier == TIER_PR:
                conformance(folder)
            else:
                run_formal(folder)
                mutation(folder)
            _run([*GUARD, "check"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
