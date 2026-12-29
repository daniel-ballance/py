"""Reconstruct full transcripts and restore incompatible provider-native summaries."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from uuid import uuid4

from pydantic_ai.capabilities import CompactionResult
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord, StepStore

from py_agent.core.agent.preview import first_prompt, prompt_preview

_ARCHIVE_KEY = "py_compaction_source"


@dataclass(frozen=True, slots=True)
class PrefixArchive:
    """Staged prefix archive ready to commit once a manual compaction is accepted."""

    run_id: str
    messages: list[ModelMessage]

    async def save(self, store: StepStore) -> None:
        await store.register_run(
            RunRecord(run_id=self.run_id, metadata={"kind": "compaction_source"})
        )
        await store.save_snapshot(
            ContinuableSnapshot(run_id=self.run_id, step_index=0, messages=self.messages)
        )


def _prepare_archive(
    original: list[ModelMessage],
    replacement: list[ModelMessage],
    part: CompactionPart,
    *,
    excerpts: Sequence[ModelMessage] | None = None,
    surviving: Sequence[ModelMessage] = (),
) -> PrefixArchive:
    key = f"py-context-{uuid4().hex}"
    part.metadata = {
        **(part.metadata or {}),
        _ARCHIVE_KEY: key,
        "py_replaced_parts": sum(len(m.parts) for m in replacement),
    }
    if excerpts is not None and isinstance(part.content, str):
        _retain_excerpts(part, excerpts, surviving)
    return PrefixArchive(run_id=key, messages=list(original))


async def archive_prefix(
    store: StepStore, messages: list[ModelMessage], result: CompactionResult
) -> None:
    """Save only the replaced prefix and its exact splice boundary, including plan reminders."""
    if result.kept_from is None:
        return
    kept = len(result.messages) - result.kept_from
    original = messages[: len(messages) - kept]
    replacement = result.messages[: result.kept_from]
    archive = _prepare_archive(
        original,
        replacement,
        result.part,
        excerpts=original if result.handler in ("summarizing", "sliding_window") else None,
        surviving=result.messages,
    )
    await archive.save(store)


def prepare_manual_archive(
    history: list[ModelMessage],
    candidate: list[ModelMessage],
    shown: Sequence[ModelMessage] | None = None,
) -> PrefixArchive | None:
    """Stage archive metadata and retained excerpts for a completed manual candidate.

    Excerpts are quoted from ``shown``, the history as the model saw it, when it is given.

    Uses the latest ``CompactionPart`` because Harness strategies decline when an earlier
    compaction falls inside the kept tail, so the newest part is the one this pass created.
    """
    found = next(
        (
            (index, part)
            for index in range(len(candidate) - 1, -1, -1)
            for part in reversed(candidate[index].parts)
            if isinstance(part, CompactionPart)
        ),
        None,
    )
    if found is None:
        return None
    holder_index, part = found
    kept = 0
    while (
        len(candidate) - 1 - kept > holder_index
        and kept < len(history)
        and candidate[len(candidate) - 1 - kept] is history[len(history) - 1 - kept]
    ):
        kept += 1
    original = history[: len(history) - kept]
    replacement = candidate[: len(candidate) - kept]
    retain_excerpts = (
        isinstance(candidate[holder_index], ModelRequest)
        and part.kind in ("summary", "truncation")
        and part.provider_name is None
        and isinstance(part.content, str)
    )
    quoted = original if shown is None else shown[: len(original)]
    return _prepare_archive(
        original,
        replacement,
        part,
        excerpts=quoted if retain_excerpts else None,
        surviving=candidate,
    )


def _latest_compaction_metadata(messages: Sequence[ModelMessage]) -> dict[str, object]:
    """Return metadata from the newest CompactionPart in a replaced prefix."""
    for message in reversed(messages):
        for part in reversed(message.parts):
            if isinstance(part, CompactionPart) and part.metadata is not None:
                return part.metadata
    return {}


def _collect_steers(original: Sequence[ModelMessage], prior: Sequence[object]) -> list[str]:
    """Collect up to three deduplicated recent mid-turn user corrections."""
    steers = [item for item in prior if isinstance(item, str)]
    seen: set[str] = set()
    for message in original:
        during_tool = any(isinstance(part, ToolReturnPart) for part in message.parts)
        for prompt in message.parts:
            if not isinstance(prompt, UserPromptPart):
                continue
            if (during_tool or message.run_id in seen) and (
                text := prompt_preview(prompt.content)
            ) is not None:
                steers.append(text)
            if message.run_id is not None:
                seen.add(message.run_id)
    return list(reversed(dict.fromkeys(reversed(steers))))[-3:]


def _visible_prompts(messages: Sequence[ModelMessage]) -> set[str]:
    """Collect prompt previews already visible verbatim in the compacted history."""
    visible: set[str] = set()
    for message in messages:
        for part in message.parts:
            if (
                isinstance(part, UserPromptPart)
                and (text := prompt_preview(part.content)) is not None
            ):
                visible.add(text)
    return visible


def _retain_excerpts(
    part: CompactionPart,
    original: Sequence[ModelMessage],
    surviving: Sequence[ModelMessage] = (),
) -> None:
    """Keep bounded user corrections that summaries of tool batches can overlook."""
    previous = _latest_compaction_metadata(original)
    raw_opening = previous.get("py_opening")
    opening = raw_opening if isinstance(raw_opening, str) else first_prompt(original)
    raw_steers = previous.get("py_steers")
    prior_steers = raw_steers if isinstance(raw_steers, list) else []
    recent_steers = _collect_steers(original, prior_steers)
    part.metadata = {**(part.metadata or {}), "py_opening": opening, "py_steers": recent_steers}
    visible = _visible_prompts(surviving)
    excerpts = [
        text
        for text in dict.fromkeys((opening, *recent_steers))
        if isinstance(text, str) and text not in str(part.content) and text not in visible
    ]
    if excerpts:
        quoted = " ".join(f"“{text}”" for text in excerpts)
        part.content = (
            f"{part.content}\n\nEarlier user messages included {quoted}. "
            "Later requests take precedence."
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
