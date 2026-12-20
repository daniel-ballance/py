"""Model-facing token economies that leave what the user sees alone.

Every request re-sends the catalog of sandboxed functions and every earlier tool result, so a few
tokens of framing in either are paid again on each later step of a conversation. A finished shell
command's handles are dropped where the tool returns, so history keeps the short form too; the
plain `run_code` text and the slim catalog types change only what goes to the model.
"""

import re
from dataclasses import dataclass, replace

from pydantic_ai import RunContext, ToolReturn
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs, WrapperCapability
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import ObjectJsonSchema, ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, AgentToolset
from pydantic_ai_harness import ToolOutputLimits
from pydantic_ai_harness.tool_output_limits import Band, Spill, Truncate

SHELL_TOOL = "shell"
CODE_TOOL = "run_code"
_TRUNCATED = "[... output truncated"
_HANDLES = re.compile(
    r"PID: (\d+) \(supervisor; [^\n]*\)\nOutput: [^\n]*\nStatus: [^\n]*\n"
    r"(\{\"pid\": \1, \"exit_code\": -?\d+\})\Z"
)


def compact_shell_text(text: str) -> str:
    """Keep a finished command's output and status line, without its log and status file paths."""
    if text.startswith(_TRUNCATED):
        return text
    return _HANDLES.sub(r"\2", text, count=1)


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


def _plain_part(part: ModelRequestPart) -> ModelRequestPart:
    if not isinstance(part, ToolReturnPart) or part.tool_name != CODE_TOOL:
        return part
    content = part.content
    if isinstance(content, dict) and content.keys() == {"output"}:
        output = content["output"]
        if isinstance(output, str):
            return replace(part, content=output)
    return part


def plain_code_output(message: ModelMessage) -> ModelMessage:
    """Return `message` with each printed-text-only `run_code` result as that text."""
    if not isinstance(message, ModelRequest):
        return message
    parts = [_plain_part(part) for part in message.parts]
    if all(new is old for new, old in zip(parts, message.parts, strict=True)):
        return message
    return replace(message, parts=parts)


class PlainCodeOutput(AbstractCapability[None]):
    """Send a `run_code` result that is only printed text as text, not as a JSON envelope.

    JSON escapes every newline and quote of the printed text. The rewrite runs per attempt, so only
    the wire request changes: history, the session store and the interfaces keep the envelope that
    cards and recall read. It is the same on every request, which keeps the cache prefix stable.
    """

    async def prepare_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        _ = ctx
        messages = [plain_code_output(message) for message in request_context.messages]
        return replace(request_context, messages=messages)


def slim_return_schema(schema: ObjectJsonSchema | None) -> ObjectJsonSchema | None:
    """Reduce the `BinaryContent` type a reader returns to the string fields code can use."""
    defs = (schema or {}).get("$defs")
    binary = defs.get("BinaryContent") if isinstance(defs, dict) else None
    if schema is None or not isinstance(defs, dict) or not isinstance(binary, dict):
        return schema
    fields = {name: {"type": "string"} for name in binary.get("required", ())}
    slim = {**binary, "properties": fields, "required": list(fields)}
    return {**schema, "$defs": {**defs, "BinaryContent": slim}}


async def _slim_returns(ctx: RunContext[None], defs: list[ToolDefinition]) -> list[ToolDefinition]:
    _ = ctx
    return [replace(td, return_schema=slim_return_schema(td.return_schema)) for td in defs]


@dataclass
class SlimReturnSchemas(WrapperCapability[None]):
    """Wrap a capability so the sandbox catalog shows its return types without framework docs."""

    def get_toolset(self) -> AgentToolset[None] | None:
        """Prepare the wrapped toolset, keeping its tools, kinds and lifecycle hooks."""
        inner = self.wrapped.get_toolset()
        return inner.prepared(_slim_returns) if isinstance(inner, AbstractToolset) else inner


def tool_result_capabilities() -> list[AbstractCapability[None]]:
    """Bound `run_code` results, then trim the framing the model does not need from tool results."""
    return [
        ToolOutputLimits(
            tools=[CODE_TOOL],
            bands=[Band(over=64_000, action=Spill(then=Truncate()))],
        ),
        CompactShellResults(),
        PlainCodeOutput(),
    ]
