"""Manual compaction candidate preparation, comparable sizing, and acceptance decisions."""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, TypedDict, Unpack

from pydantic_ai import RunContext
from pydantic_ai.capabilities import (
    AbstractCapability,
    CombinedCapability,
    CompactionRequest,
    CompactionResult,
    WrapperCapability,
)
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ToolReturnPart,
    post_compaction_window,
)
from pydantic_ai.models import Model, infer_model
from pydantic_ai_harness.compaction import ClearToolResults, compact_now, estimate_token_count
from pydantic_ai_harness.step_persistence import StepStore

from py_agent.core.agent.context import (
    COMPACTED_TOOL_PLACEHOLDER,
    SessionCompaction,
    build_compaction_capability,
)
from py_agent.core.agent.native_history import (
    PrefixArchive,
    prepare_manual_archive,
    restore_history,
)
from py_agent.plugins.request_hooks import RequestHooks
from py_agent.plugins.session import SessionExtension
from py_agent.protocol import CompactionSummary


class ManualOptions(TypedDict, total=False):
    keep_recent_messages: int | None
    focus: str | None
    extensions: tuple[SessionExtension, ...]
    request_hooks: tuple[RequestHooks, ...]


@dataclass
class _ShownHistory(WrapperCapability[None]):
    """Remember the history as request hooks left it, which is all a summary may quote."""

    messages: list[ModelMessage] = field(default_factory=list)

    async def compact_history(
        self, ctx: RunContext[None], request: CompactionRequest
    ) -> CompactionResult | None:
        self.messages.extend(request.messages)
        return await self.wrapped.compact_history(ctx, request)


@dataclass(frozen=True, slots=True)
class ManualDecision:
    """Outcome of preparing a manual compaction candidate prior to persistence."""

    summary: CompactionSummary
    messages: list[ModelMessage]
    archive: PrefixArchive | None = None


def tool_returns(messages: Sequence[ModelMessage]) -> list[ToolReturnPart]:
    """Return every tool-return part across request messages in order."""
    return [
        part
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]


def _is_opaque_part(part: CompactionPart) -> bool:
    return part.kind == "opaque" or (part.encrypted_content is not None and not part.has_content())


def estimate_comparable_tokens(messages: Sequence[ModelMessage]) -> int | None:
    """Estimate active-window tokens with transient request instructions stripped."""
    window = post_compaction_window(messages)
    if any(
        isinstance(part, CompactionPart) and _is_opaque_part(part)
        for msg in window
        for part in msg.parts
    ):
        return None
    normalized = [
        replace(msg, instructions=None)
        if isinstance(msg, ModelRequest) and msg.instructions is not None
        else msg
        for msg in window
    ]
    return estimate_token_count(normalized)


def should_accept_compaction(
    before: Sequence[ModelMessage], candidate: Sequence[ModelMessage]
) -> tuple[bool, int | None, int | None]:
    """Accept a manual candidate only when comparable estimated tokens strictly shrink."""
    tokens_before = estimate_comparable_tokens(before)
    tokens_candidate = estimate_comparable_tokens(candidate)
    if tokens_before is None or tokens_candidate is None:
        return True, None, None
    return tokens_candidate < tokens_before, tokens_before, tokens_candidate


def _build_strategy(
    effective: list[ModelMessage],
    keep_recent_messages: int | None,
    extensions: tuple[SessionExtension, ...],
) -> AbstractCapability[None]:
    if keep_recent_messages is not None:
        recent = effective[max(0, len(effective) - max(0, keep_recent_messages)) :]
        strategy: AbstractCapability[None] = ClearToolResults(
            keep_pairs=len(tool_returns(recent)), placeholder=COMPACTED_TOOL_PLACEHOLDER
        )
    else:
        strategy = build_compaction_capability()
    if extensions:
        return SessionCompaction(wrapped=strategy, extensions=extensions, store=None)
    return strategy


def _unchanged(
    thread_id: str,
    messages: list[ModelMessage],
    count: int,
    *,
    skip_reason: Literal["not_smaller"] | None = None,
    tokens: tuple[int | None, int | None] = (None, None),
) -> ManualDecision:
    summary = CompactionSummary(
        thread_id=thread_id,
        messages_before=count,
        messages_after=count,
        cleared_tool_returns=0,
        compacted=False,
        skip_reason=skip_reason,
        estimated_tokens_before=tokens[0],
        estimated_tokens_candidate=tokens[1],
    )
    return ManualDecision(summary=summary, messages=messages)


async def prepare_manual_compaction(
    store: StepStore,
    thread_id: str,
    checkpoint: list[ModelMessage],
    *,
    model: Model | str,
    **options: Unpack[ManualOptions],
) -> ManualDecision:
    """Prepare a manual compaction candidate in memory and reject non-shrinking results.

    Request hooks run only when a model writes the summary. Clearing tool results calls no model,
    so the saved history keeps its original text.
    """
    if not checkpoint:
        return _unchanged(thread_id, checkpoint, 0)
    resolved_model = infer_model(model)
    effective = await restore_history(store, checkpoint, resolved_model)
    keep_recent = options.get("keep_recent_messages")
    strategy = _build_strategy(effective, keep_recent, options.get("extensions", ()))
    shown = _ShownHistory(strategy)
    calls_model = keep_recent is None
    hooks = options.get("request_hooks", ()) if calls_model else ()
    candidate = await compact_now(
        CombinedCapability([*hooks, shown]),
        effective,
        model=resolved_model,
        conversation_id=thread_id,
        focus=options.get("focus"),
    )
    if candidate == effective:
        return _unchanged(thread_id, checkpoint, len(effective))
    archive = (
        prepare_manual_archive(effective, candidate, shown.messages)
        if keep_recent is None
        else None
    )
    accepted, tokens_before, tokens_candidate = should_accept_compaction(effective, candidate)
    if not accepted:
        return _unchanged(
            thread_id,
            checkpoint,
            len(effective),
            skip_reason="not_smaller",
            tokens=(tokens_before, tokens_candidate),
        )
    cleared = sum(p.content == COMPACTED_TOOL_PLACEHOLDER for p in tool_returns(candidate))
    previous = sum(p.content == COMPACTED_TOOL_PLACEHOLDER for p in tool_returns(effective))
    return ManualDecision(
        summary=CompactionSummary(
            thread_id=thread_id,
            messages_before=len(effective),
            messages_after=len(candidate),
            cleared_tool_returns=max(0, cleared - previous),
            compacted=True,
            estimated_tokens_before=tokens_before,
            estimated_tokens_candidate=tokens_candidate,
        ),
        messages=candidate,
        archive=archive,
    )
