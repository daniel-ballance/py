"""Reconstruct full transcripts and restore incompatible provider-native summaries."""

from dataclasses import replace
from uuid import uuid4

from pydantic_ai.capabilities import CompactionResult
from pydantic_ai.messages import CompactionPart, ModelMessage, ModelResponse
from pydantic_ai.models import Model
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord, StepStore

from py_agent.core.agent.preview import first_prompt

_ARCHIVE_KEY = "py_compaction_source"


async def archive_prefix(
    store: StepStore, messages: list[ModelMessage], result: CompactionResult
) -> None:
    """Save only the replaced prefix and its exact splice boundary, including plan reminders."""
    if result.kept_from is None:
        return
    kept = len(result.messages) - result.kept_from
    original = messages[: len(messages) - kept]
    key = f"py-context-{uuid4().hex}"
    await store.register_run(RunRecord(run_id=key, metadata={"kind": "compaction_source"}))
    await store.save_snapshot(ContinuableSnapshot(run_id=key, step_index=0, messages=original))
    result.part.metadata = {
        **(result.part.metadata or {}),
        _ARCHIVE_KEY: key,
        "py_replaced_parts": sum(len(m.parts) for m in result.messages[: result.kept_from]),
    }
    if result.handler == "summarizing" and isinstance(result.part.content, str):
        opening = next(
            (
                p.metadata["py_opening"]
                for m in original
                for p in m.parts
                if isinstance(p, CompactionPart)
                and p.metadata is not None
                and "py_opening" in p.metadata
            ),
            None,
        ) or first_prompt(original)
        if isinstance(opening, str) and opening:
            result.part.metadata["py_opening"] = opening
            if opening not in result.part.content:
                result.part.content += (
                    f"\n\nThe original request began with “{opening}”. "
                    "Later instructions take precedence."
                )


def _tail(messages: list[ModelMessage], count: int) -> list[ModelMessage]:
    """Count parts because the Harness merges adjacent requests across the summary boundary."""
    for index, message in enumerate(messages):
        if count < len(message.parts):
            return [replace(message, parts=message.parts[count:]), *messages[index + 1 :]]
        count -= len(message.parts)
    return []


async def restore_transcript(store: StepStore, messages: list[ModelMessage]) -> list[ModelMessage]:
    """Follow saved cutovers backwards, leaving the serving model's history untouched."""
    seen: set[str] = set()
    while True:
        entry = next(
            (
                (index, part.metadata)
                for index in range(len(messages) - 1, -1, -1)
                for part in messages[index].parts
                if isinstance(part, CompactionPart)
                and part.metadata is not None
                and _ARCHIVE_KEY in part.metadata
            ),
            None,
        )
        if entry is None:
            return messages
        index, meta = entry
        key = meta[_ARCHIVE_KEY]
        boundary = meta.get("py_replaced_parts", sum(len(m.parts) for m in messages[: index + 1]))
        if not isinstance(key, str) or not key.startswith("py-context-") or key in seen:
            return messages
        if not isinstance(boundary, int) or not 0 < boundary <= sum(len(m.parts) for m in messages):
            return messages
        snapshot = await store.latest_snapshot(run_id=key)
        if snapshot is None:
            return messages
        seen.add(key)
        messages = [*snapshot.messages, *_tail(messages, boundary)]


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
