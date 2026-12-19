"""Context policy, shared by live runs and idle manual compaction."""

from dataclasses import dataclass

from pydantic_ai import AgentRunResult, RunContext
from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionRequest,
    CompactionResult,
    NativeCompaction,
    WrapperCapability,
)
from pydantic_ai.messages import ModelMessage, ModelResponse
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

from py_agent.config import PySettings
from py_agent.core.agent.native_history import (
    StoredNativeCompaction,
    archive_native,
    restore_history,
)
from py_agent.plugins import PluginRegistry
from py_agent.plugins.builtin.background_compaction import (
    BackgroundCompaction,
    BackgroundCompactionPlugin,
)
from py_agent.plugins.session import SessionExtension

CLEAR_FRACTION = 0.70
COMPACT_FRACTION = 0.85
COMPACTED_TOOL_PLACEHOLDER = "[compacted tool result]"


def build_compaction_capability(
    store: StepStore | None = None, *, speculative: bool = False
) -> FallbackCompaction[None]:
    """Use the serving model's on-demand API when available, then portable strategies."""
    strategies: list[AbstractCapability[None]] = [
        StoredNativeCompaction(store=store)
        if store is not None and not speculative
        else NativeCompaction(),
        SummarizingCompaction(keep_messages=16),
    ]
    if not speculative:
        strategies.append(SlidingWindowCompaction(keep_messages=8))
    return FallbackCompaction(fallback_chain=strategies)


def build_background(settings: PySettings, registry: PluginRegistry) -> BackgroundCompaction | None:
    for plugin in registry.plugins:
        if isinstance(plugin, BackgroundCompactionPlugin):
            return plugin.build(
                registry.context_for(plugin, settings),
                build_compaction_capability(speculative=True),
            )
    return None


@dataclass
class ContextThresholds(AbstractCapability[None]):
    """Measure once per attempt and scope the cheaper threshold to tool clearing."""

    clear: ClearToolResults[None]
    store: StepStore | None
    background: BackgroundCompaction | None = None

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
        thread = ctx.conversation_id
        bg = self.background
        if bg is not None and thread is not None:
            bg.check_model(thread, request_context.model)
            if used * 100 >= window * bg.options.compact_at:
                ctx.request_compaction(reason="threshold")
            elif used * 100 >= window * bg.options.prepare_at:
                ctx.request_compaction(reason="threshold", capability=self)
            elif used * 100 >= window * bg.options.clear_at:
                ctx.request_compaction(reason="threshold", capability=self.clear)
        elif used > window * COMPACT_FRACTION:
            ctx.request_compaction(reason="threshold")
        elif used > window * CLEAR_FRACTION:
            ctx.request_compaction(reason="threshold", capability=self.clear)
        return request_context

    async def compact_history(
        self, ctx: RunContext[None], request: CompactionRequest
    ) -> CompactionResult | None:
        if self.background is None or ctx.conversation_id is None:
            return None
        if request.capabilities is not None and any(c is self for c in request.capabilities):
            cleared = await self.clear.compact_history(ctx, request)
            if cleared is not None:
                self.background.discard(ctx.conversation_id)
            else:
                history = ctx.messages[:-1]
                if history and isinstance(history[-1], ModelResponse) and history[-1].tool_calls:
                    history.pop()
                self.background.offer(
                    ctx.conversation_id, request.conversation_request.model, history
                )
            return cleared
        result = self.background.take(ctx.conversation_id, request)
        if result is not None and self.store is not None:
            await archive_native(self.store, request, result)
        return result

    async def after_run(
        self, ctx: RunContext[None], *, result: AgentRunResult[str]
    ) -> AgentRunResult[str]:
        bg = self.background
        if (
            bg is None
            or ctx.conversation_id is None
            or not isinstance(ctx.model, Model)
            or result.output is None
            or any(c.handler != self.clear.strategy_id for c in result.compactions)
        ):
            return result
        if bg.stats(ctx.conversation_id).state != "idle":
            return result
        history = result.all_messages()
        window = ctx.model.context_window or DEFAULT_CONTEXT_WINDOW
        if estimate_context_tokens(history) * 100 >= window * bg.options.prepare_at:
            bg.offer(ctx.conversation_id, ctx.model, history)
        return result


@dataclass(kw_only=True)
class SessionCompaction(WrapperCapability[None]):
    """Carry plugin context across a successful compaction, including the cutover request."""

    extensions: tuple[SessionExtension, ...]

    async def compact_history(
        self, ctx: RunContext[None], request: CompactionRequest
    ) -> CompactionResult | None:
        result = await self.wrapped.compact_history(ctx, request)
        if result is not None and ctx.conversation_id is not None and result.kept_from is not None:
            for extension in self.extensions:
                result.kept_from = await extension.after_compaction(
                    ctx.conversation_id, result.messages, result.kept_from
                )
        return result


def context_capabilities(
    store: StepStore | None,
    background: BackgroundCompaction | None = None,
    extensions: tuple[SessionExtension, ...] = (),
) -> list[AbstractCapability[None]]:
    clear: ClearToolResults[None] = ClearToolResults(
        keep_pairs=3, min_clear_tokens=2048, placeholder=COMPACTED_TOOL_PLACEHOLDER
    )
    handlers: list[AbstractCapability[None]] = [
        ContextThresholds(clear=clear, store=store, background=background),
        build_compaction_capability(store),
        clear,
    ]
    if extensions:
        handlers = [
            SessionCompaction(wrapped=handler, extensions=extensions) for handler in handlers
        ]
    return [
        ClampOversizedMessages(max_part_tokens=50_000),
        *handlers,
        ReportContextUsage(measure_after_compaction=True),
    ]
