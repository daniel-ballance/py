"""SHIM(pydantic-ai-harness): Keep Shell job files separate and refine interactive checks.

Shell hardcodes its jobs directory under the command's working directory and rejects all
`ssh` and `sudo` invocations via a broad prefix regex. Override only the job location and
interactive-command check, preserving the harness's directory/symlink checks, operator and
command allow/deny lists, permissions rules, and timeouts. Each toolset owns its own state
workspace so concurrent sessions never swap a module-level path.

Remove when: review-by: 2027-06-01
"""

import os
import shlex
from dataclasses import dataclass, replace
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.toolsets import ToolsetTool
from pydantic_ai.workspaces import LocalWorkspaceBackend, Workspace
from pydantic_ai_harness._workspace import metadata_dir, restrict_metadata_dir
from pydantic_ai_harness.shell import Shell, ShellToolset
from pydantic_ai_harness.shell._policy import (
    is_interactive_command as upstream_is_interactive_command,
)

from py_agent._shims.pydantic_ai_harness.shell_local_launch import (
    FastLocalJobWorkspace,
    is_local_posix_workspace,
)
from py_agent._shims.pydantic_ai_harness.shell_policy import is_interactive_command

_JOB_TOOLS = frozenset({"shell", "start_command", "check_command", "stop_command"})


class _JobToolset(ShellToolset[None]):
    state: Workspace

    async def for_run(self, ctx: RunContext[None]) -> _JobToolset:
        _ = ctx
        if not self._persist_cwd:
            return self
        copy_toolset = _JobToolset(
            allowed_commands=self._allowed_commands,
            denied_commands=self._denied_commands,
            denied_operators=self._denied_operators,
            default_timeout=self._default_timeout,
            max_output_chars=self._max_output_chars,
            max_file_bytes=self._max_file_bytes,
            max_log_bytes=self._max_log_bytes,
            persist_cwd=self._persist_cwd,
            allow_interactive=self._allow_interactive,
            env=self._env,
            denied_env_patterns=self._denied_env_patterns,
            secret_env=self._secret_env,
            tools=self._tools,
            id=self.id,
        )
        copy_toolset.state = self.state
        return copy_toolset

    def _check_command(self, command: str) -> None:
        if self._allow_interactive:
            super()._check_command(command)
            return
        interactive = is_interactive_command(command)
        if not interactive and not upstream_is_interactive_command(command):
            super()._check_command(command)
            return
        if "\x00" in command:
            msg = "The command contains a NUL byte, which cannot be passed to a process."
            raise ModelRetry(msg)
        try:
            os.fsencode(command)
        except UnicodeEncodeError as exc:
            msg = "The command contains characters that cannot be encoded for the operating system."
            raise ModelRetry(msg) from exc
        if interactive:
            msg = f"Interactive commands are not allowed. Command: {command!r}"
            raise PermissionError(msg)
        if (matched_op := self._first_denied_operator(command)) is not None:
            msg = f"Shell operator {matched_op!r} is not allowed."
            raise PermissionError(msg)
        self._check_executable_policy(command)

    def _check_executable_policy(self, command: str) -> None:
        try:
            tokens = shlex.split(command)
        except ValueError:
            return
        executable = tokens[0]
        if self._denied_commands and executable in self._denied_commands:
            msg = f"Command {executable!r} is denied."
            raise PermissionError(msg)
        if self._allowed_commands and executable not in self._allowed_commands:
            msg = f"Command {executable!r} is not in the allowed list."
            raise PermissionError(msg)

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
