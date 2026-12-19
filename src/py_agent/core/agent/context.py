"""Context policy, shared by live runs and idle manual compaction."""

from dataclasses import dataclass

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, NativeCompaction
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import Model, ModelRequestContext
from pydantic_ai_harness.compaction import (
    DEFAULT_CONTEXT_WINDOW,
    ClampOversizedMessages,
    ClearToolResults,
    FallbackCompaction,
    ReportContextUsage,
    SlidingWindowCompaction,
    SummarizingCompaction,
    estimate_context_tokens,
)
from pydantic_ai_harness.step_persistence import StepStore

from py_agent.core.agent.native_history import StoredNativeCompaction, restore_history

CLEAR_FRACTION = 0.70
COMPACT_FRACTION = 0.85
COMPACTED_TOOL_PLACEHOLDER = "[compacted tool result]"


def build_compaction_capability(store: StepStore | None = None) -> FallbackCompaction[None]:
    """Use the serving model's on-demand API when available, then portable strategies."""
    return FallbackCompaction(
        fallback_chain=[
            StoredNativeCompaction(store=store) if store is not None else NativeCompaction(),
            SummarizingCompaction(keep_messages=16),
            SlidingWindowCompaction(keep_messages=8),
        ]
    )


@dataclass
class ContextThresholds(AbstractCapability[None]):
    """Measure once per attempt and scope the cheaper threshold to tool clearing."""

    clear: ClearToolResults[None]
    store: StepStore | None

    async def process_history(
        self, ctx: RunContext[None], messages: list[ModelMessage]
    ) -> list[ModelMessage]:
        if self.store is None or not isinstance(ctx.model, Model):
            return messages
        return await restore_history(self.store, messages, ctx.model)

    async def prepare_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        window = request_context.model.context_window or DEFAULT_CONTEXT_WINDOW
        used = estimate_context_tokens(
            request_context.messages,
            model_request_parameters=request_context.model_request_parameters,
        )
        if used > window * COMPACT_FRACTION:
            ctx.request_compaction(reason="threshold")
        elif used > window * CLEAR_FRACTION:
            ctx.request_compaction(reason="threshold", capability=self.clear)
        return request_context


def context_capabilities(store: StepStore | None) -> list[AbstractCapability[None]]:
    clear: ClearToolResults[None] = ClearToolResults(
        keep_pairs=3, min_clear_tokens=2048, placeholder=COMPACTED_TOOL_PLACEHOLDER
    )
    return [
        ClampOversizedMessages(max_part_tokens=50_000),
        ContextThresholds(clear=clear, store=store),
        build_compaction_capability(store),
        clear,
        ReportContextUsage(measure_after_compaction=True),
    ]
