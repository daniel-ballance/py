"""Keep bounded session picker text in unlisted StepStore metadata, never in new turns."""

from uuid import uuid4

from pydantic_ai.messages import ModelMessage
from pydantic_ai_harness.step_persistence import RunRecord, StepStore

from py_agent.core.agent.preview import first_prompt, prompt_preview


def prompt_titles(messages: list[ModelMessage]) -> dict[str, str]:
    first = first_prompt(messages)
    latest = first_prompt(messages, latest=True)
    titles = {"preview": first} if first is not None else {}
    if latest is not None and latest != first:
        titles["latest_prompt"] = latest
    return titles


async def _persist(store: StepStore, fields: dict[str, str]) -> None:
    if fields:
        await store.register_run(
            RunRecord(
                run_id=f"py-titles-{uuid4().hex}", metadata={"kind": "session_titles", **fields}
            )
        )


async def index_steer(
    store: StepStore, thread: str, prompt: str, *, run_id: str | None = None
) -> None:
    target = run_id
    if target is None:
        records = await store.list_runs(conversation_id=thread)
        target = records[-1].run_id if records else None
    if target is not None and (title := prompt_preview(prompt)) is not None:
        await _persist(store, {f"latest_prompt/{target}": title})


class SessionTitles:
    """Collect missing first and last titles in one append, since StepStore runs are immutable."""

    def __init__(self, store: StepStore, records: list[RunRecord], cache: dict[str, str]) -> None:
        self.store = store
        self.cache = cache
        self.index: dict[str, str] = {}
        self.new: dict[str, str] = {}
        for record in records:
            if record.conversation_id is None and record.metadata.get("kind") == "session_titles":
                self.index.update(record.metadata)
                for key, value in record.metadata.items():
                    if key.startswith("preview/"):
                        self.cache[key.removeprefix("preview/")] = value

    async def resolve(self, records: list[RunRecord]) -> tuple[str | None, str | None]:
        title = None
        for record in records:
            title = record.metadata.get("preview") or self.cache.get(record.run_id)
            if title is None:
                title = await self._backfill(record)
            if title is not None:
                break
        for record in reversed(records):
            if record.metadata.get("kind") == "manual_compaction":
                continue
            key = f"latest_prompt/{record.run_id}"
            latest = self.index.get(key) or record.metadata.get("latest_prompt")
            if (
                latest is None
                and "preview" not in record.metadata
                and record.run_id not in self.cache
            ):
                await self._backfill(record)
                latest = self.index.get(key)
            if latest is not None or "preview" in record.metadata or record.run_id in self.cache:
                return title, latest
        return title, None

    async def _backfill(self, record: RunRecord) -> str | None:
        snapshot = await self.store.latest_snapshot(run_id=record.run_id)
        if snapshot is None:
            return None
        titles = prompt_titles(snapshot.messages)
        for field, value in titles.items():
            key = f"{field}/{record.run_id}"
            self.new[key] = self.index[key] = value
        if (title := titles.get("preview")) is not None:
            self.cache[record.run_id] = title
        return titles.get("preview")

    async def save(self) -> None:
        await _persist(self.store, self.new)
