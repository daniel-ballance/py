"""SQLite StepPersistence helpers for Py sessions."""

from datetime import UTC, datetime

from pydantic_ai.messages import ModelMessage
from pydantic_ai_harness.step_persistence import SqliteStepStore, StepStore, continue_run

from py_agent.config import PySettings
from py_agent.protocol import SessionSummary


def create_step_store(settings: PySettings) -> SqliteStepStore:
    """Create the SQLite StepPersistence store, creating parent directories if needed."""
    db_path = settings.resolved_session_db
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteStepStore(database=db_path)


async def load_thread_history(
    store: StepStore,
    thread_id: str,
) -> list[ModelMessage] | None:
    """Load the latest settled message history for a conversation thread."""
    runs = await store.list_runs(conversation_id=thread_id)
    if len(runs) == 0:
        return None
    for record in reversed(runs):
        try:
            return await continue_run(store, run_id=record.run_id)
        except LookupError:
            continue
    return None


async def summarize_sessions(store: StepStore) -> list[SessionSummary]:
    """Aggregate persisted runs into per-thread summaries sorted newest first."""
    runs = await store.list_runs()
    grouped: dict[str, list[tuple[str, datetime]]] = {}
    for record in runs:
        thread_id = record.conversation_id
        if thread_id is None:
            continue
        grouped.setdefault(thread_id, []).append((record.run_id, record.started_at))

    summaries: list[SessionSummary] = []
    for thread_id, entries in grouped.items():
        entries.sort(key=lambda item: item[1])
        last_run_id, last_started_at = entries[-1]
        summaries.append(
            SessionSummary(
                thread_id=thread_id,
                run_count=len(entries),
                last_run_id=last_run_id,
                last_started_at=last_started_at,
            )
        )
    epoch = datetime.fromtimestamp(0, tz=UTC)
    summaries.sort(
        key=lambda item: item.last_started_at if item.last_started_at is not None else epoch,
        reverse=True,
    )
    return summaries
