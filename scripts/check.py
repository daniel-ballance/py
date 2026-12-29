"""Run Py's checks: a fast tier while you work, a merge tier and everything."""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UV = ["uv", "run", "--locked"]
FORMAL = [*UV, "--group", "formal"]
BASE = os.environ.get("CHECK_BASE", "origin/main")
EVERYTHING = 3
FAST_TESTS = [
    f"tests/test_{name}.py"
    for name in ("config", "plugins", "bootstrap", "cli", "decisions", "session_resume")
]


def _run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def _test_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    env.pop("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", None)
    env.pop("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", None)
    env["PY_OFFLINE_MODELS"] = "1"
    return env


def run_static(*, fix: bool = False) -> None:
    """Check everything that needs no running code."""
    _run([*UV, "ruff", "check", *(["--fix"] if fix else []), "."])
    _run([*UV, "ruff", "format", *([] if fix else ["--check"]), "."])
    _run([*UV, "ty", "check"])
    _run([*UV, "tach", "check"])
    _run([*UV, "tach", "check-external"])
    _run([*UV, "ast-grep", "scan"])
    _run([*UV, "rumdl", "check", "README.md", "AGENTS.md", "verification/scenarios.md"])
    _run([*UV, "python", "scripts/check_files.py"])


def require_no_skips(junit: str) -> None:
    """Refuse a green run that left tests out."""
    if skipped := junit.count("<skipped"):
        msg = f"{skipped} skipped, which proves nothing. Fix or delete the tests listed above."
        raise SystemExit(msg)


def run_tests(folder: Path) -> None:
    """Run every test, skip none, and cover every changed line."""
    _run(
        [
            *UV,
            "pytest",
            "tests",
            "--hypothesis-profile=ci",
            "--timeout=120",
            "-rs",
            "--cov=py_agent",
            "--cov=examples/py-project-info/src",
            "--cov-fail-under=85",
            "--cov-report=term",
            f"--cov-report=xml:{folder}/coverage.xml",
            f"--junitxml={folder}/junit.xml",
        ],
        env=_test_env(),
    )
    require_no_skips((folder / "junit.xml").read_text(encoding="utf-8"))
    compare = ["--compare-branch", BASE, "--include-untracked", "--fail-under", "100"]
    _run([*UV, "diff-cover", f"{folder}/coverage.xml", *compare])


def run_merge_gate(folder: Path) -> None:
    """Run everything a pull request must pass, except mutation testing and the proofs."""
    run_static()
    _run([*UV, "ast-grep", "test"])
    _run([*UV, "python", "verification/check_sync.py"])
    _run([*UV, "vulture", "src", "--min-confidence", "85", "--ignore-names", "cls"])
    run_tests(folder)
    _run([*UV, "python", "scripts/check_floors.py"])
    _run([*UV, "python", "scripts/verify_live.py"])
    _run([*UV, "python", "-m", "verification.conformance", "--report", f"{folder}/model.json"])


def run_mutation() -> None:
    _run([*UV, "--group", "mutation", "python", "scripts/mutate.py"], env=_test_env())


def run_formal(folder: Path) -> None:
    """Check the TLA+ model, its replay against the code, and the Z3 and CrossHair proofs."""
    _run([*UV, "python", "verification/check_sync.py"])
    _run([*FORMAL, "ty", "check", "verification/proofs"])
    replay = ["-m", "verification.conformance", "--report", f"{folder}/model.json", "--formal"]
    _run([*UV, "python", *replay])
    _run([*FORMAL, "pytest", "verification/proofs/"], env=_test_env())
    crosshair = ["-k", "usage", "--hypothesis-profile=crosshair", "--timeout=120"]
    _run(
        [*FORMAL, "pytest", "tests/properties/test_lifecycle_properties.py", *crosshair],
        env=_test_env(),
    )


def main() -> int:
    """Run the requested checks."""
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tier", type=int, choices=(1, 2, 3), default=1)
    mode.add_argument("--live", action="store_true")
    mode.add_argument(
        "--providers",
        nargs="*",
        metavar="PROVIDER[:MODEL]",
        help="Use real subscription quota for the named providers or all signed-in providers.",
    )
    mode.add_argument("--formal", action="store_true")
    mode.add_argument("--mutation", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="py-reports-") as raw:
        folder = Path(raw)
        if args.providers is not None:
            extras = ["--extra", "subscriptions", "--extra", "web"]
            _run([*UV, *extras, "python", "scripts/verify_providers.py", *args.providers])
        elif args.live:
            _run([*UV, "python", "scripts/verify_live.py"])
        elif args.mutation:
            run_mutation()
        elif args.formal:
            run_formal(folder)
        elif args.tier == 1:
            run_static(fix=True)
            _run([*UV, "pytest", *FAST_TESTS], env=_test_env())
        else:
            run_merge_gate(folder)
            if args.tier == EVERYTHING:
                run_mutation()
                run_formal(folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
