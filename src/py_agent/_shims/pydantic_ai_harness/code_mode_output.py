"""SHIM(pydantic-ai-harness): Send a printed-text-only `run_code` result as text, not JSON.

`CodeMode` returns `{"output": <printed text>}` even when a snippet only printed, and JSON escapes
every newline and quote of that text. The harness has no option for a plain-text result, so the
envelope is replaced in each model request. History, the session store and the interfaces keep
the envelope that tool cards and recall read, and the rewrite is the same on every request, which
keeps the cache prefix stable.

Remove when: review-by: 2027-06-01
"""

from dataclasses import replace

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelRequestPart, ToolReturnPart
from pydantic_ai.models import ModelRequestContext

CODE_TOOL = "run_code"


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
    """Rewrite printed-text-only `run_code` results in the request sent to the model."""

    async def prepare_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        _ = ctx
        messages = [plain_code_output(message) for message in request_context.messages]
        return replace(request_context, messages=messages)
