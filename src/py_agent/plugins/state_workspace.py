"""A local workspace for tools whose state outlives an agent run."""

import asyncio
from pathlib import Path

from pydantic_ai.workspaces import LocalWorkspaceBackend

from py_agent.config.paths import workspace_state_dir


class StateWorkspace(LocalWorkspaceBackend):
    """Create the state root on first use even when a custom database lives elsewhere."""

    def __init__(self, workspace: Path) -> None:
        self.root = workspace_state_dir(workspace)
        super().__init__(self.root)

    async def working_dir(self) -> str:
        await asyncio.to_thread(self.root.mkdir, mode=0o700, parents=True, exist_ok=True)
        return await super().working_dir()
