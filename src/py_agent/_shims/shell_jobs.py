"""SHIM(pydantic-ai-harness): Keep Shell job files in a separate local workspace.

Shell hardcodes its jobs directory under the command's working directory. Override only the
job location, preserving the harness's directory and symlink checks. Each toolset owns its
own state workspace so concurrent sessions never swap a module-level path.

Remove when: review-by: 2027-06-01
"""

from dataclasses import dataclass
from pathlib import Path

from pydantic_ai import RunContext
from pydantic_ai.workspaces import LocalWorkspaceBackend, Workspace
from pydantic_ai_harness._workspace import metadata_dir, restrict_metadata_dir
from pydantic_ai_harness.shell import Shell, ShellToolset


class _JobToolset(ShellToolset[None]):
    state: Workspace

    async def _jobs_base(self, ctx: RunContext[None]) -> str:
        if (directory := self._jobs_dirs.get(ctx.workspace)) is None:
            directory = await metadata_dir(self.state, "shell")
            await restrict_metadata_dir(self.state)
            self._jobs_dirs[ctx.workspace] = directory
        return directory


@dataclass(kw_only=True)
class StateShell(Shell[None]):
    """Run commands in the project and keep their supervisor files under Py's state root."""

    state_dir: Path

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
        tools.state = Workspace(LocalWorkspaceBackend(self.state_dir))
        return tools
