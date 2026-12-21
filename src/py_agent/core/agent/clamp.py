"""The oversized-part clamp, without estimating parts too short to ever trip it."""

from pydantic_ai import RunContext
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai_harness.compaction import ClampOversizedMessages

_MOST_TOKENS_PER_CHARACTER = 3


def _has_long_part(message: ModelMessage, chars: int) -> bool:
    """Measure what the clamp measures: response text, and a call's arguments as compact JSON."""
    if not isinstance(message, ModelResponse):
        return False
    for part in message.parts:
        if isinstance(part, TextPart):
            size = len(part.content)
        elif isinstance(part, ToolCallPart):
            size = len(part.args_as_json_str())
        else:
            continue
        if size > chars:
            return True
    return False


class ClampLongParts(ClampOversizedMessages[None]):
    """Hand a request to the Harness clamp only when a part is long enough to be oversized.

    The clamp estimates the tokens of every response part of the history, twice, before every
    request. Its built-in estimate charges a character three tokens at most (a code point
    outside the BMP), so a part no longer than a third of the limit cannot be clamped and the
    request can go as it is. A character limit or a custom tokenizer has no such bound: those
    always take the full path.
    """

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if self._within_bound(ctx, request_context):
            return request_context
        return await super().before_model_request(ctx, request_context)

    def _within_bound(self, ctx: RunContext[None], request_context: ModelRequestContext) -> bool:
        limit = self.max_part_tokens
        if limit is None or self.max_part_chars is not None or self.tokenizer is not None:
            return False
        chars = limit // _MOST_TOKENS_PER_CHARACTER
        messages = {id(m): m for m in (*request_context.messages, *ctx.messages)}
        return not any(_has_long_part(message, chars) for message in messages.values())
