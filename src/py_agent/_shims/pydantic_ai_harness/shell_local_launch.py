"""SHIM(pydantic-ai-harness): Shorten the handshake for local POSIX shell jobs.

Harness polls status.json and launch.ready at 100 ms on both sides of every job start.
Only change the fixed supervisor code in the pinned launcher. The working directory, job
options and actual command are separate and stay intact. Retire this when Harness ships
low-latency launch synchronization for local jobs.

Remove when: review-by: 2027-06-01
"""

import hashlib
from collections.abc import Mapping
from typing import TypedDict, Unpack

from pydantic_ai.workspaces import (
    AuthorityWorkspace,
    CommandResult,
    LocalWorkspaceBackend,
    Workspace,
    WorkspaceCommand,
    WrapperWorkspace,
)
from pydantic_ai.workspaces.workspace import workspace_layers

_SUPERVISOR = "dfda9360c291fcc1a6eaa703f75eda4c576d9efd9c29e526a1255df20b1c7bfc"

_BACKOFF = """__py_poll=$((__py_poll + 1))
  case "$__py_poll" in
    [1-5]) __py_delay=0.001 ;;
    [6-9]) __py_delay=0.01 ;;
    *) __py_delay=0.1 ;;
  esac
  sleep "$__py_delay" """


def is_local_posix_workspace(workspace: Workspace) -> bool:
    """Only the stock POSIX backend and plain authority wrappers allow this optimization."""
    *wrappers, backend = workspace_layers(workspace)
    return backend is LocalWorkspaceBackend and all(w is AuthorityWorkspace for w in wrappers)


def rewrite_local_launch_command(command: WorkspaceCommand) -> WorkspaceCommand:
    """Adapt the pinned launcher, keeping the user command in the last argument intact.

    The suffix after the final " wrapper=" in Job._launch_script is fixed. Both processes
    initialize their own poll counter and fall back to the stock interval for slow starts.
    """
    match command:
        case ["sh", "-c", script, "sh", user_command]:
            prefix, marker, supervisor = script.rpartition(" wrapper=")
        case _:
            return command
    if not marker or hashlib.sha256(supervisor.encode()).hexdigest() != _SUPERVISOR:
        return command
    supervisor = (
        supervisor.replace("publish null\n", "publish null\n__py_poll=0\n")
        .replace('while [ ! -e "$dir/status.json"', '__py_poll=0\nwhile [ ! -e "$dir/status.json"')
        .replace("sleep 0.1 ", _BACKOFF)
        .replace(
            "sleep 0.01 2> /dev/null",
            '{ [ "$wait" = "$wait_whole" ] || sleep 0.001 2> /dev/null; }',
        )
    )
    return ["sh", "-c", prefix + marker + supervisor, "sh", user_command]


class _RunOptions(TypedDict, total=False):
    shell: bool
    env: Mapping[str, str] | None
    timeout: float | None
    cwd: str | None


class FastLocalJobWorkspace(WrapperWorkspace):
    """Delegate to the original workspace, including all policy and output handling."""

    async def run(self, command: WorkspaceCommand, **options: Unpack[_RunOptions]) -> CommandResult:
        if not options.get("shell", False):
            command = rewrite_local_launch_command(command)
        return await super().run(command, **options)
