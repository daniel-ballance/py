"""Run the named decisions from scratch and include every selected outcome in the score.

Functions a branch adds to an already mutated file are selected automatically, so extracting a
helper out of a named decision cannot drop it from the gate.
"""

import ast
import fnmatch
import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TARGETS = (
    "py_agent.protocol.lifecycle.*",
    "py_agent.plugins.workspace_files.x__resolve_workspace_file__mutmut_*",
    "py_agent.config.loader.x__merge_config_layers__mutmut_*",
    "py_agent.config.loader.x__merge_nested_tables__mutmut_*",
    "py_agent.plugins.builtin.background_compaction_runner.x__canonical__mutmut_*",
    "py_agent.plugins.builtin.background_compaction_runner.x__prefix_cut__mutmut_*",
    "py_agent.plugins.builtin.background_compaction_runner.*_Prepared*splice__mutmut_*",
    "py_agent.plugins.builtin.permissions_policy.*Policy*resolve__mutmut_*",
)


def function_globs(source: str, module: str) -> set[str]:
    """Name each top-level function and method the way mutmut names its mutants."""
    found: set[str] = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            found.add(f"{module}.x_{node.name}__mutmut_*")
        elif isinstance(node, ast.ClassDef):
            found.update(
                f"{module}.xǁ{node.name}ǁ{item.name}__mutmut_*"
                for item in node.body
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef)
            )
    return found


def added_targets(base: str) -> tuple[str, ...]:
    """Select functions in mutated files that `base` does not have and no target names."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    added: set[str] = set()
    for path in config["tool"]["mutmut"]["only_mutate"]:
        module = path.removeprefix("src/").removesuffix(".py").replace("/", ".")
        before = subprocess.run(
            ["git", "show", f"{base}:{path}"], cwd=ROOT, capture_output=True, text=True, check=False
        )
        old = function_globs(before.stdout, module) if before.returncode == 0 else set()
        added |= function_globs((ROOT / path).read_text(encoding="utf-8"), module) - old
    return tuple(
        sorted(
            glob
            for glob in added
            if not any(fnmatch.fnmatchcase(glob, target) for target in TARGETS)
        )
    )


def main(report: Path) -> None:
    command = [sys.executable, "-m", "mutmut"]
    base = os.environ.get("SLOP_GUARD_BASE", "main")
    subprocess.run(["git", "rev-parse", "--verify", f"{base}^{{commit}}"], cwd=ROOT, check=True)
    added = added_targets(base)
    subprocess.run([*command, "run", "--max-children", "1", *TARGETS, *added], check=True)
    raw = subprocess.check_output([*command, "results", "--all", "true"], text=True)
    results = raw.splitlines()
    with report.open("w", encoding="utf-8") as output:
        for target in (*TARGETS, *added):
            matches = [
                r for r in results if fnmatch.fnmatchcase(r.strip().partition(":")[0], target)
            ]
            if not matches and target in TARGETS:
                msg = f"No mutations found for {target}"
                raise ValueError(msg)
            output.writelines(f"{row}\n" for row in matches)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
