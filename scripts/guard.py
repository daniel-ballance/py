"""Run a pinned Slop Guard outside the project, even with a dirty sibling checkout."""

import io
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

PIN = "65bab28d151e2202d1b3a864d707d566ab384fdf"
REPOSITORY = "https://github.com/daniel-ballance/slop-guard.git"


def _source(directory: Path) -> Path:
    source = Path(os.environ.get("SLOP_GUARD_FROM", Path.home() / "Code/slop-guard"))
    if not source.exists() and "SLOP_GUARD_FROM" not in os.environ:
        source = directory / "repository"
        subprocess.run(["git", "init", "--bare", "-q", str(source)], check=True)
        subprocess.run(
            ["git", "-C", str(source), "fetch", "--depth=1", REPOSITORY, PIN], check=True
        )
    archive = subprocess.check_output(
        ["git", "-C", str(source), "archive", PIN, "src", "pyproject.toml", "uv.lock", "README.md"]
    )
    project = directory / "scanner"
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        files.extractall(project, filter="data")
    return project


def main() -> int:
    if not sys.argv[1:]:
        msg = "Usage: python scripts/guard.py check|plan|verify|evidence|approve [--base main]"
        raise SystemExit(msg)
    command, *args = sys.argv[1:]
    if command == "check":
        args.append("--protect-configs")
    elif command == "inventory":
        command = "check"
    if sys.argv[1] in {"check", "plan", "verify", "evidence", "approve"} and not any(
        arg == "--base" or arg.startswith("--base=") for arg in args
    ):
        args.extend(["--base", os.environ.get("SLOP_GUARD_BASE", "main")])
    with tempfile.TemporaryDirectory(prefix="py-guard-") as folder:
        project = _source(Path(folder))
        env = os.environ.copy()
        for key in ("UV_PROJECT_ENVIRONMENT", "VIRTUAL_ENV", "PYTHONPATH"):
            env.pop(key, None)
        return subprocess.run(
            [
                "uv",
                "run",
                "--project",
                str(project),
                "--locked",
                "--link-mode",
                "copy",
                "--no-dev",
                "slop-guard",
                command,
                ".",
                *args,
            ],
            env=env,
            check=False,
        ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
