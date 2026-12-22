"""Window-aware recent-context retention for portable compaction strategies."""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, CompactionRequest, CompactionResult
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    SystemPromptPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai_harness.compaction import (
    DEFAULT_CONTEXT_WINDOW,
    SlidingWindowCompaction,
    SummarizingCompaction,
    estimate_message_tokens,
    is_pinned,
    resolve_context_window,
)

from py_agent._shims.pydantic_ai_slim.private import lookup_context_window
from py_agent.config.providers import price_provider

RECENT_TOKEN_DIVISOR = 10
MAX_RECENT_TOKENS = 8_192
_MIN_FOCUSED_TURNS = 2


def active_context_window(model: Model) -> int:
    """Return the active model's effective context window in tokens."""
    return (
        resolve_context_window(model)
        or lookup_context_window(price_provider(model.system), model.model_name)
        or DEFAULT_CONTEXT_WINDOW
    )


def recent_token_floor(model: Model) -> int:
    """Protect up to 10% of the active model window, capped at 8,192 tokens."""
    return max(1, min(active_context_window(model) // RECENT_TOKEN_DIVISOR, MAX_RECENT_TOKENS))


def _trim_empty_tail(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """Drop a trailing empty request placeholder before measuring or slicing."""
    if len(messages) > 1 and isinstance(messages[-1], ModelRequest) and not messages[-1].parts:
        return list(messages[:-1])
    return list(messages)


def _latest_compaction_index(messages: Sequence[ModelMessage]) -> int | None:
    """Return the index of the latest message containing a CompactionPart."""
    for index in range(len(messages) - 1, -1, -1):
        if any(isinstance(part, CompactionPart) for part in messages[index].parts):
            return index
    return None


def _below_fresh_floor(messages: list[ModelMessage], floor: int) -> bool:
    """Return True when fresh content since the latest compaction is below the token floor."""
    trimmed = _trim_empty_tail(messages)
    latest_idx = _latest_compaction_index(trimmed)
    if latest_idx is None:
        return False
    boundary = trimmed[latest_idx]
    remaining = [
        part for part in boundary.parts if not isinstance(part, (CompactionPart, SystemPromptPart))
    ]
    if remaining and isinstance(boundary, ModelRequest):
        measured = [
            *trimmed[:latest_idx],
            replace(boundary, parts=remaining),
            *trimmed[latest_idx + 1 :],
        ]
        fresh_tokens = sum(estimate_message_tokens(measured)[latest_idx:])
    else:
        fresh_tokens = sum(estimate_message_tokens(trimmed)[latest_idx + 1 :])
    return fresh_tokens < floor


def _is_genuine_user_part(part: ModelRequestPart) -> bool:
    """Return True for a non-pinned user prompt part."""
    return isinstance(part, UserPromptPart) and not is_pinned(part)


def _is_tool_reply(part: ModelRequestPart) -> bool:
    """Return True for a tool return or tool retry prompt without using deprecated classes."""
    return isinstance(part, ToolReturnPart) or (
        part.part_kind == "retry-prompt" and getattr(part, "tool_name", None) is not None
    )


def _starts_new_run(previous_run_id: str | None, later: Sequence[ModelMessage]) -> bool:
    """Return True when the next response belongs to a distinct run from the previous response."""
    following_run_id = next(
        (message.run_id for message in later if isinstance(message, ModelResponse)),
        None,
    )
    return (
        previous_run_id is not None
        and following_run_id is not None
        and previous_run_id != following_run_id
    )


def _latest_user_turn_length(messages: list[ModelMessage]) -> int | None:
    """Return the message count of the newest active user turn when at least two turns exist."""
    trimmed = _trim_empty_tail(messages)
    latest_idx = _latest_compaction_index(trimmed)
    active_start = 0 if latest_idx is None else latest_idx
    starts: list[int] = []
    previous_run_id: str | None = None
    for index in range(active_start, len(trimmed)):
        message = trimmed[index]
        if isinstance(message, ModelResponse):
            previous_run_id = message.run_id
            continue
        if any(_is_genuine_user_part(part) for part in message.parts) and (
            not any(_is_tool_reply(part) for part in message.parts)
            or _starts_new_run(previous_run_id, trimmed[index + 1 :])
        ):
            starts.append(index)
    if len(starts) < _MIN_FOCUSED_TURNS:
        return None
    return len(trimmed) - starts[-1]


def _can_copy_opening(messages: Sequence[ModelMessage]) -> bool:
    """Return False when the first user request also carries a tool reply that would orphan."""
    first = next(
        (
            message
            for message in messages
            if isinstance(message, ModelRequest)
            and any(_is_genuine_user_part(part) for part in message.parts)
        ),
        None,
    )
    return first is None or not any(_is_tool_reply(part) for part in first.parts)


@dataclass
class WindowedSummary(AbstractCapability[None]):
    """Run summarizing compaction with a window-aware recent-context token floor."""

    base: SummarizingCompaction[None] = field(default_factory=SummarizingCompaction)

    async def compact_history(
        self, ctx: RunContext[None], request: CompactionRequest
    ) -> CompactionResult | None:
        floor = recent_token_floor(request.conversation_request.model)
        focused_manual = request.reason == "manual" and bool((request.focus or "").strip())
        result: CompactionResult | None = None
        if request.reason == "context_overflow" or not _below_fresh_floor(request.messages, floor):
            result = await replace(self.base, keep_tokens=floor).compact_history(ctx, request)
        if result is not None or not focused_manual:
            return result
        keep_messages = _latest_user_turn_length(request.messages)
        if keep_messages is None:
            return None
        return await replace(
            self.base, keep_tokens=None, keep_messages=keep_messages
        ).compact_history(ctx, request)


@dataclass
class WindowedSliding(AbstractCapability[None]):
    """Run sliding-window compaction with the same window-aware token floor."""

    base: SlidingWindowCompaction[None] = field(default_factory=SlidingWindowCompaction)

    async def compact_history(
        self, ctx: RunContext[None], request: CompactionRequest
    ) -> CompactionResult | None:
        floor = recent_token_floor(request.conversation_request.model)
        if request.reason != "context_overflow" and _below_fresh_floor(request.messages, floor):
            return None
        preserve_first = _can_copy_opening(request.messages)
        return await replace(
            self.base,
            keep_tokens=floor,
            preserve_first_user_message=preserve_first,
        ).compact_history(ctx, request)
