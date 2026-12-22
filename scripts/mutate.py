"""Run the named decisions from scratch and include every selected outcome in the score."""

import fnmatch
import subprocess
import sys
from pathlib import Path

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


def main(report: Path) -> None:
    command = [sys.executable, "-m", "mutmut"]
    subprocess.run([*command, "run", "--max-children", "1", *TARGETS], check=True)
    raw = subprocess.check_output([*command, "results", "--all", "true"], text=True)
    results = raw.splitlines()
    with report.open("w", encoding="utf-8") as output:
        for target in TARGETS:
            matches = [
                r for r in results if fnmatch.fnmatchcase(r.strip().partition(":")[0], target)
            ]
            if not matches:
                msg = f"No mutations found for {target}"
                raise ValueError(msg)
            output.writelines(f"{row}\n" for row in matches)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
