"""Model-facing token economies that leave what the user sees alone.

Every request re-sends every earlier tool result, so a few tokens of framing in one are paid again
on each later step of a conversation. A finished shell command's handles are dropped where the
tool returns, so history keeps the short form too; the plain `run_code` text changes only what
goes to the model.
"""

from dataclasses import replace

from pydantic_ai import RunContext, ToolReturn
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness import ToolOutputLimits
from pydantic_ai_harness.tool_output_limits import Band, Spill, Truncate, WorkspaceOverflowStore

from py_agent._shims.code_mode_description import BriefRunCode
from py_agent._shims.code_mode_output import CODE_TOOL, PlainCodeOutput
from py_agent._shims.code_mode_spill_reader import FileReadSpills
from py_agent._shims.harness_shell_text import compact_shell_text
from py_agent.config import PySettings
from py_agent.config.paths import workspace_state_dir

SHELL_TOOL = "shell"


class CompactShellResults(AbstractCapability[None]):
    """Drop the handles of a `shell` command that finished in the foreground with all its output.

    Its tool description already tells the model that such a command needs no further reads, so the
    log and status paths only cost tokens. Background jobs, commands still running at their timeout,
    and truncated output keep every handle, since those are what the model reads next.
    """

    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        _ = ctx, tool_def
        if call.tool_name != SHELL_TOOL or args.get("mode", "foreground") != "foreground":
            return result
        if not isinstance(result, ToolReturn) or not isinstance(result.return_value, str):
            return result
        metadata = result.metadata if isinstance(result.metadata, dict) else {}
        exit_code = metadata.get("exit_code")
        if not isinstance(exit_code, int) or metadata.get("truncated"):
            return result
        return replace(result, return_value=compact_shell_text(result.return_value))


def tool_result_capabilities(settings: PySettings) -> list[AbstractCapability[None]]:
    """Bound `run_code` results, then trim the framing the model does not need from tool results."""
    state = workspace_state_dir(settings.resolved_workspace)
    limits = FileReadSpills if "read_file" in settings.filesystem_tools else ToolOutputLimits
    return [
        limits(
            store=WorkspaceOverflowStore(workspace=LocalWorkspaceBackend(state)),
            tools=[CODE_TOOL],
            bands=[Band(over=64_000, action=Spill(then=Truncate()))],
        ),
        CompactShellResults(),
        PlainCodeOutput(),
        BriefRunCode(),
    ]
