"""Retain the prefix behind provider-only compaction items for model switches and forks."""

from dataclasses import dataclass
from uuid import uuid4

from pydantic_ai import RunContext
from pydantic_ai.capabilities import CompactionRequest, CompactionResult, NativeCompaction
from pydantic_ai.messages import CompactionPart, ModelMessage, ModelResponse
from pydantic_ai.models import Model
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord, StepStore

_ARCHIVE_KEY = "py_compaction_source"


@dataclass(kw_only=True)
class StoredNativeCompaction(NativeCompaction):
    """Keep an unlisted StepStore snapshot of exactly the prefix a native item replaces."""

    store: StepStore

    async def compact_history(
        self, ctx: RunContext[None], request: CompactionRequest
    ) -> CompactionResult | None:
        result = await super().compact_history(ctx, request)
        if result is not None:
            await archive_native(self.store, request, result)
        return result


async def archive_native(
    store: StepStore, request: CompactionRequest, result: CompactionResult
) -> None:
    """Write the original messages only when serving a provider-native compaction."""
    if result.part.provider_name is None or result.kept_from is None:
        return
    kept = len(result.messages) - result.kept_from
    original = request.messages[: len(request.messages) - kept]
    key = f"py-context-{uuid4().hex}"
    await store.register_run(RunRecord(run_id=key, metadata={"kind": "compaction_source"}))
    await store.save_snapshot(ContinuableSnapshot(run_id=key, step_index=0, messages=original))
    result.part.metadata = {**(result.part.metadata or {}), _ARCHIVE_KEY: key}


def _foreign_item(messages: list[ModelMessage], model: Model) -> tuple[int, CompactionPart] | None:
    for index, message in enumerate(messages):
        if isinstance(message, ModelResponse):
            for part in message.parts:
                if isinstance(part, CompactionPart) and not model.accepts_stateless_artifacts(
                    message, part
                ):
                    return index, part
    return None


async def restore_history(
    store: StepStore, messages: list[ModelMessage], model: Model
) -> list[ModelMessage]:
    """Expand incompatible native items, retaining all turns since each compaction."""
    seen: set[str] = set()
    while (foreign := _foreign_item(messages, model)) is not None:
        index, part = foreign
        key = (part.metadata or {}).get(_ARCHIVE_KEY)
        if not isinstance(key, str) or not key.startswith("py-context-") or key in seen:
            msg = (
                "This provider cannot read the saved compaction. Resume with the original provider."
            )
            raise ValueError(msg)
        seen.add(key)
        snapshot = await store.latest_snapshot(run_id=key)
        if snapshot is None:
            msg = "The source history for this compaction is unavailable."
            raise ValueError(msg)
        messages = [*snapshot.messages, *messages[index + 1 :]]
    return messages
