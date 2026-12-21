"""State, plugin, native-compaction, and SQLite durability tests for manual compaction."""

from pathlib import Path

import pytest
from pydantic_ai.messages import (
    CapabilityLoadDeltaPart,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolAvailabilityDeltaPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai_harness.planning import PlanItem, PlanReminderPart, SqlitePlanStore
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    RunRecord,
    SqliteStepStore,
    StepStore,
)

from py_agent.core.agent.native_history import restore_history, restore_transcript
from py_agent.core.session.store import (
    compact_thread_history,
    fork_thread_history,
    load_thread_history,
)
from py_agent.plugins.builtin.plan_session import PlanSession


def _pairs(count: int, *, user: str = "ask ", reply: str = "reply ") -> list[ModelMessage]:
    return [
        message
        for i in range(count)
        for message in (
            ModelRequest(parts=[UserPromptPart(f"{user}{i}")]),
            ModelResponse(parts=[TextPart(f"{reply}{i}")]),
        )
    ]


def _summary_model(text: str, *, context_window: int = 260) -> FunctionModel:
    def _respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(text)])

    return FunctionModel(_respond, profile=ModelProfile(context_window=context_window))


async def _seed(store: StepStore, thread_id: str, messages: list[ModelMessage]) -> None:
    run_id = f"seed-{thread_id}"
    await store.register_run(
        RunRecord(run_id=run_id, conversation_id=thread_id, agent_name="py", metadata={})
    )
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id=run_id,
            step_index=0,
            messages=messages,
            conversation_id=thread_id,
            agent_name="py",
            state="complete",
        )
    )


class _NativeCompactionModel(FunctionModel):
    def __init__(self, part: CompactionPart, *, system_name: str = "native-a") -> None:
        self._part = part
        self._system_name = system_name
        super().__init__(
            lambda _m, _i: ModelResponse(parts=[TextPart("unused")]),
            profile=ModelProfile(
                context_window=200_000,
                supports_compaction_on_demand=True,
                compaction_instructions="replaces_prompt",
            ),
        )

    @property
    def system(self) -> str:
        return self._system_name

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        _ = instructions
        assert request_context.messages
        part = CompactionPart(
            content=self._part.content,
            encrypted_content=self._part.encrypted_content,
            kind=self._part.kind,
            provider_name=self.system,
        )
        return ModelResponse(parts=[part], provider_name=self.system)


class _ForeignModel(FunctionModel):
    def __init__(self, summary_text: str, *, context_window: int = 260) -> None:
        super().__init__(
            lambda _m, _i: ModelResponse(parts=[TextPart(summary_text)]),
            profile=ModelProfile(context_window=context_window),
        )

    @property
    def system(self) -> str:
        return "foreign-b"


async def test_plan_reminder_tips_small_history_and_persists_on_large_history(
    tmp_path: Path,
) -> None:
    plan_db = tmp_path / "plans.db"
    plan_items = [
        PlanItem(id=f"s{i}", content=f"Implement verification step {i} fully", status="pending")
        for i in range(6)
    ]
    plan_session = PlanSession(database=plan_db)
    store = InMemoryStepStore()

    await SqlitePlanStore(str(plan_db), session="small").set_items(plan_items)
    small_history = _pairs(15)
    await _seed(store, "small", small_history)
    before_runs = await store.list_runs()

    rejected = await compact_thread_history(
        store, "small", model=_summary_model("ask 0"), extensions=(plan_session,)
    )
    assert not rejected.compacted
    assert rejected.skip_reason == "not_smaller"
    assert await store.list_runs() == before_runs

    await SqlitePlanStore(str(plan_db), session="large").set_items(plan_items)
    large_history = _pairs(15, user="detailed request " * 25, reply="detailed answer " * 25)
    await _seed(store, "large", large_history)

    accepted = await compact_thread_history(
        store, "large", model=_summary_model("concise summary"), extensions=(plan_session,)
    )
    assert accepted.compacted
    loaded = await load_thread_history(store, "large")
    assert loaded is not None
    assert any(isinstance(part, PlanReminderPart) for msg in loaded for part in msg.parts)
    assert [m.parts for m in await restore_transcript(store, loaded)] == [
        m.parts for m in large_history
    ]


async def test_capability_and_tool_deltas_preserved_and_unwound_cleanly() -> None:
    store = InMemoryStepStore()
    history = _pairs(15, user="long request " * 20, reply="long reply " * 20)
    history[0] = ModelRequest(
        parts=[
            UserPromptPart("long request " * 20 + "0"),
            CapabilityLoadDeltaPart(loaded=["py"]),
            ToolAvailabilityDeltaPart(tools_added=["extra_tool"]),
        ]
    )
    await _seed(store, "deltas", history)

    result = await compact_thread_history(store, "deltas", model=_summary_model("short"))

    assert result.compacted
    loaded = await load_thread_history(store, "deltas")
    assert loaded is not None
    parts = [part for msg in loaded for part in msg.parts]
    assert any(isinstance(p, CapabilityLoadDeltaPart) and p.loaded == ["py"] for p in parts)
    assert any(
        isinstance(p, ToolAvailabilityDeltaPart) and p.tools_added == ["extra_tool"] for p in parts
    )
    restored = await restore_transcript(store, loaded)
    assert len(restored) == len(history)
    assert [m.parts for m in restored] == [m.parts for m in history]


@pytest.mark.parametrize("encrypted", [False, True])
@pytest.mark.parametrize(
    ("summary_text", "expected_compacted"),
    [
        ("short", True),
        ("a" * 188, False),
        ("Oversized readable native summary. " * 60, False),
    ],
)
async def test_readable_native_compaction_is_size_checked(
    *, encrypted: bool, summary_text: str, expected_compacted: bool
) -> None:
    store = InMemoryStepStore()
    history = _pairs(15)
    await _seed(store, "native-readable", history)
    before_runs = await store.list_runs()
    model = _NativeCompactionModel(
        CompactionPart(
            content=summary_text,
            encrypted_content="sig-123" if encrypted else None,
            kind="summary",
        )
    )

    result = await compact_thread_history(store, "native-readable", model=model)

    assert result.compacted is expected_compacted
    assert result.estimated_tokens_before is not None
    assert result.estimated_tokens_candidate is not None
    if expected_compacted:
        assert result.skip_reason is None
        assert result.estimated_tokens_candidate < result.estimated_tokens_before
    else:
        assert result.skip_reason == "not_smaller"
        if summary_text == "a" * 188:
            assert result.estimated_tokens_candidate == result.estimated_tokens_before
        else:
            assert result.estimated_tokens_candidate > result.estimated_tokens_before
        assert await store.list_runs() == before_runs


async def test_opaque_native_compaction_accepted_and_foreign_rejection_preserves_checkpoint(
    tmp_path: Path,
) -> None:
    plan_db = tmp_path / "opaque_plans.db"
    items = [
        PlanItem(id=f"p{i}", content=f"Large checklist item {i} " * 8, status="pending")
        for i in range(6)
    ]
    await SqlitePlanStore(str(plan_db), session="opaque").set_items(items)
    store = InMemoryStepStore()
    history = _pairs(15)
    await _seed(store, "opaque", history)

    native_model = _NativeCompactionModel(
        CompactionPart(content=None, encrypted_content="opaque", kind="opaque")
    )
    adopted = await compact_thread_history(
        store, "opaque", model=native_model, extensions=(PlanSession(database=plan_db),)
    )
    assert adopted.compacted
    assert adopted.skip_reason is None
    assert adopted.estimated_tokens_before is None
    assert adopted.estimated_tokens_candidate is None

    saved_checkpoint = await load_thread_history(store, "opaque")
    assert saved_checkpoint is not None
    assert "opaque" in str(saved_checkpoint)
    runs_after_adopt = await store.list_runs()

    foreign = _ForeignModel("Oversized foreign summary. " * 120)
    expanded = await restore_history(store, saved_checkpoint, foreign)
    assert "opaque" not in str(expanded)
    assert len(expanded) == len(history) + 1
    assert [m.parts for m in expanded[:-1]] == [m.parts for m in history]
    assert len(expanded[-1].parts) == 1
    assert isinstance(expanded[-1].parts[0], PlanReminderPart)

    rejected = await compact_thread_history(store, "opaque", model=foreign)
    assert not rejected.compacted
    assert rejected.skip_reason == "not_smaller"
    assert await store.list_runs() == runs_after_adopt
    assert await load_thread_history(store, "opaque") == saved_checkpoint


async def test_sqlite_end_to_end_rejection_leaves_db_completely_unchanged(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "sessions.db"
    store = SqliteStepStore(database=db_path)
    history = _pairs(15)
    await _seed(store, "sqlite-thread", history)
    before_runs = await store.list_runs()

    result = await compact_thread_history(
        store, "sqlite-thread", model=_summary_model("Summary of prior context. " * 120)
    )
    assert not result.compacted
    assert result.skip_reason == "not_smaller"

    reopened = SqliteStepStore(database=db_path)
    assert await reopened.list_runs() == before_runs
    loaded = await load_thread_history(reopened, "sqlite-thread")
    assert loaded == history
    assert await restore_transcript(reopened, loaded) == history

    async def _no_log(_tid: str, _msgs: list[ModelMessage]) -> None:
        return None

    forked = await fork_thread_history(reopened, "sqlite-thread", initialize=_no_log)
    assert await load_thread_history(reopened, forked.thread_id) == history
