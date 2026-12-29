"""Run core tests against the oldest direct dependency versions pyproject.toml allows.

The lockfile only proves the newest versions work. This proves each declared minimum does too.
"""

import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = (
    "tests/test_agent_baseline.py",
    "tests/test_bootstrap.py",
    "tests/test_cli.py",
    "tests/test_plugins.py",
    "tests/test_provider_claude.py",
)


def lock_date() -> list[str]:
    """Ignore releases newer than the committed lockfile so reruns resolve identically."""
    git = ["git", "-C", str(ROOT)]
    if subprocess.run([*git, "diff", "--quiet", "HEAD", "--", "uv.lock"], check=False).returncode:
        return []
    date = subprocess.check_output([*git, "log", "-1", "--format=%cI", "--", "uv.lock"], text=True)
    return ["--exclude-newer", date.strip()] if date.strip() else []


def main() -> None:
    env = {**os.environ, "PYDANTIC_AI_NO_BANNER": "1", "PY_OFFLINE_MODELS": "1"}
    with tempfile.TemporaryDirectory(prefix="py-floors-") as raw:
        python = f"{raw}/venv/bin/python"
        subprocess.run(["uv", "venv", "-q", "--python", "3.15", f"{raw}/venv"], check=True)
        install = ["uv", "pip", "install", "-q", "--python", python, "--group", "dev"]
        resolve = ["--resolution", "lowest-direct", *lock_date(), "-e", ".[claude,mcp,web]"]
        subprocess.run([*install, *resolve], cwd=ROOT, check=True)
        pytest = [python, "-m", "pytest", "-q", "-p", "no:tach", "-p", "no:cacheprovider"]
        subprocess.run([*pytest, "-W", "default", *TESTS], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
