"""Check one named regression against the candidate and a clean copy of the merge base."""

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _case(root: Path, name: str, expected: str) -> str:
    if not name.isidentifier() or not expected.strip():
        msg = "Use an unparameterized pytest function and a nonempty assertion message"
        raise ValueError(msg)
    result = subprocess.run(
        ["uv", "run", "--locked", "pytest", "tests", "-k", name, "-q", "--tb=short", "-rf"],
        cwd=root,
        env={k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "VIRTUAL_ENV"}},
        capture_output=True,
        text=True,
        check=False,
    )
    failures = re.findall(r"^FAILED (\S+)", result.stdout, re.MULTILINE)
    actual = re.findall(r"^E\s+AssertionError: (.+)$", result.stdout, re.MULTILINE)
    if (
        result.returncode != 1
        or len(failures) != 1
        or not failures[0].endswith(f"::{name}")
        or len(actual) != 1
        or expected not in actual[0]
    ):
        msg = f"Expected base assertion for {name}: {result.stdout[-1200:]} {result.stderr[-400:]}"
        raise ValueError(msg)
    return actual[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--case", action="append", nargs=2, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    base = subprocess.check_output(["git", "merge-base", args.base, "HEAD"], text=True).strip()
    archive = subprocess.check_output(["git", "archive", base])
    with tempfile.TemporaryDirectory(prefix="py-regression-") as raw:
        root = Path(raw)
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            source.extractall(root, filter="data")
        shutil.copytree(
            ROOT / "tests",
            root / "tests",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        failures = {}
        for name, expected in args.case:
            observed = _case(root, name, expected)
            failures[name] = {"kind": "assertion", "message": observed}
            if args.report is None:
                subprocess.run(["uv", "run", "--locked", "pytest", "tests", "-k", name], check=True)
    data = json.dumps({"base_sha": base, "failures": failures})
    if args.report is not None:
        args.report.write_text(data)
    print(data)


if __name__ == "__main__":
    main()
