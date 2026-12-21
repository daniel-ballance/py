"""SHIM(pydantic-ai-harness): Read spilled `run_code` results with `read_file` in Code Mode.

Outside Code Mode, `ToolOutputLimits`' `read_tool_result` and `grep_tool_result` step aside for
`FileSystem`'s `read_file` (`unless_tool_kind`), and the spill marker names `read_file`. Code Mode
renders its sandbox catalog without applying `unless_tool_kind`, and the marker looks for a reader
among top-level tools, where only `run_code` is. So both readers ride in every request (about 400
tokens) and the marker names `read_tool_result`; a store kept outside the run's workspace gets that
hint too. This drops the readers and rewrites the marker's hint to `read_file(path=...)`, which
Py's host-wide file tools can follow to the spill's absolute path.

Remove when: review-by: 2027-06-01
"""

import re
from dataclasses import replace

from pydantic_ai import RunContext, ToolReturn
from pydantic_ai.capabilities import ValidatedToolArgs
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import ToolDefinition
from pydantic_ai_harness import ToolOutputLimits

_HINT = re.compile(
    r" Read it with \w+\(handle=(?P<handle>'[^']*'|\"[^\"]*\"), offset=0, limit=200, "
    r"from_end=False, pattern=None\)\."
)


def point_hint_at_read_file(text: str) -> str:
    """Replace the first `read_tool_result` hint in a spill marker with a `read_file` one."""
    return _HINT.sub(lambda m: f" Read it with read_file(path={m['handle']}).", text, count=1)


class FileReadSpills(ToolOutputLimits[None]):
    """`ToolOutputLimits` without its reader tools, whose spill markers point at `read_file`."""

    def get_toolset(self) -> None:
        return None

    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        reduced = await super().after_tool_execute(
            ctx, call=call, tool_def=tool_def, args=args, result=result
        )
        if not isinstance(reduced, ToolReturn):
            return reduced
        value, content = reduced.return_value, reduced.content
        return replace(
            reduced,
            return_value=point_hint_at_read_file(value) if isinstance(value, str) else value,
            content=point_hint_at_read_file(content) if isinstance(content, str) else content,
        )
