"""Workspace authority shared by Py and YAML specialists."""

from collections.abc import Sequence
from pathlib import Path

lazy from pydantic_ai.capabilities import LocalWorkspace

from py_agent.config import PySettings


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
