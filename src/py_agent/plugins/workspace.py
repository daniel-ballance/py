"""Workspace authority shared by Py and YAML specialists."""

from collections.abc import Sequence
from pathlib import Path

lazy from pydantic_ai.capabilities import LocalWorkspace
lazy from pydantic_ai_harness import FileSystem

from py_agent.config import PySettings
lazy from py_agent._shims.pydantic_ai_harness.shell_jobs import StateShell
lazy from py_agent.plugins.state_workspace import StateWorkspace


def local_workspace(
    settings: PySettings, *, skill_dirs: Sequence[Path] = ()
) -> LocalWorkspace[None]:
    """Keep user instructions and enabled skill roots authoritative in any folder."""
    if settings.project_trusted:
        return LocalWorkspace(settings.resolved_workspace)
    sources = (*settings.resolved_global_context_files, *skill_dirs)
    return LocalWorkspace(
        settings.resolved_workspace,
        authority="none",
        path_authority={str(path): "operator" for path in sources},
    )


def host_file_system(tools: Sequence[str]) -> FileSystem[None]:
    """Let the file tools reach the whole host, as `shell` already can, like Harness `Coder`.

    Relative paths still resolve from the workspace. Permissions modes, rules and
    `protected_paths` check these tools as before, and files outside the workspace keep no
    instruction authority, so trust is unchanged. The default read-only patterns match at any
    depth, so `.git`, `.env`, keys and secrets stay unwritable by these tools wherever they are.
    """
    return FileSystem(root_dir="/", tools=tools)


def host_shell(settings: PySettings) -> StateShell:
    """Keep parent and specialist job logs together, outside the working tree."""
    return StateShell(
        state=StateWorkspace(settings.resolved_workspace),
        tools=settings.shell_tools,
        denied_commands=[],
    )
