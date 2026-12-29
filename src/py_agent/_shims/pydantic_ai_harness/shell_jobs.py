"""SHIM(pydantic-ai-harness): Keep Shell job files in a separate local workspace.

Shell hardcodes its jobs directory under the command's working directory. Override the job
location, preserving the harness's directory and symlink checks, and the refusal of ssh and sudo
(see `shell_interactive`). Each toolset owns its own state workspace so concurrent sessions never
swap a module-level path.

Remove when: review-by: 2027-06-01
"""

import re
from dataclasses import dataclass, replace
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.toolsets import ToolsetTool
from pydantic_ai.workspaces import LocalWorkspaceBackend, Workspace
from pydantic_ai_harness._workspace import metadata_dir, restrict_metadata_dir
from pydantic_ai_harness.shell import Shell, ShellToolset

from py_agent._shims.pydantic_ai_harness.shell_interactive import (
    NON_INTERACTIVE_HINT,
    cannot_prompt,
)
from py_agent._shims.pydantic_ai_harness.shell_local_launch import (
    FastLocalJobWorkspace,
    is_local_posix_workspace,
)

_ASKS_FOR_LOGIN = re.compile(r"(?:ssh|sudo)\s")
_JOB_TOOLS = frozenset({"shell", "start_command", "check_command", "stop_command"})


class _JobToolset(ShellToolset[None]):
    state: Workspace

    def _check_command(self, command: str) -> None:
        """Lift only the interactive refusal, so every other upstream check still applies."""
        opted_in = self._allow_interactive
        lifted = opted_in or cannot_prompt(command)
        if not lifted and _ASKS_FOR_LOGIN.match(command.strip()):
            msg = f"This could wait for input, so it was not run. {NON_INTERACTIVE_HINT}"
            raise PermissionError(msg)
        self._allow_interactive = lifted
        try:
            super()._check_command(command)
        finally:
            self._allow_interactive = opted_in

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[None],
        tool: ToolsetTool[None],
    ) -> object:
        if name in _JOB_TOOLS and is_local_posix_workspace(ctx.workspace):
            ctx = replace(ctx, workspace=FastLocalJobWorkspace(ctx.workspace))
        return await super().call_tool(name, tool_args, ctx, tool)

    async def _jobs_base(self, ctx: RunContext[None]) -> str:
        workspace = ctx.workspace
        if isinstance(workspace, FastLocalJobWorkspace):
            workspace = workspace.wrapped
        if (directory := self._jobs_dirs.get(workspace)) is None:
            directory = await metadata_dir(self.state, "shell")
            await restrict_metadata_dir(self.state)
            self._jobs_dirs[workspace] = directory
        return directory


@dataclass(kw_only=True)
class StateShell(Shell[None]):
    """Run commands in the project and keep their supervisor files under Py's state root."""

    state: LocalWorkspaceBackend

    def _make_toolset(self) -> ShellToolset[None]:
        tools = _JobToolset(
            allowed_commands=self.allowed_commands,
            denied_commands=self.denied_commands,
            denied_operators=self.denied_operators,
            default_timeout=self.default_timeout,
            max_output_chars=self.max_output_chars,
            max_file_bytes=self.max_file_bytes,
            max_log_bytes=self.max_log_bytes,
            persist_cwd=self.persist_cwd,
            allow_interactive=self.allow_interactive,
            env=self.env,
            denied_env_patterns=self.denied_env_patterns,
            secret_env=self.secret_env,
            tools=self.tools,
            id=self.id or "shell",
        )
        tools.state = Workspace(self.state)
        return tools
