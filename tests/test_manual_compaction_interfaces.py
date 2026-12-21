"""Protocol, TUI slash-command, and HTTP boundary tests for manual compaction."""

from pathlib import Path
from typing import cast

import httpx2
import pytest
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.core.session.store import create_step_store, load_thread_history
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui.session.commands import SlashCommandRouter
from py_agent.protocol import AgentRuntime, CompactionSummary


def test_compaction_summary_model_validate_accepts_legacy_five_field_dict() -> None:
    summary = CompactionSummary.model_validate(
        {
            "thread_id": "t1",
            "messages_before": 10,
            "messages_after": 5,
            "cleared_tool_returns": 2,
            "compacted": True,
        }
    )
    assert summary.thread_id == "t1"
    assert summary.compacted is True
    assert summary.skip_reason is None
    assert summary.estimated_tokens_before is None
    assert summary.estimated_tokens_candidate is None


class _StubCompactRuntime:
    def __init__(self, summary: CompactionSummary) -> None:
        self._summary = summary

    async def compact_session(self, _thread_id: str, **_kwargs: object) -> CompactionSummary:
        return self._summary


@pytest.mark.parametrize(
    ("summary", "expected_notice"),
    [
        (
            CompactionSummary(
                thread_id="t1",
                messages_before=30,
                messages_after=30,
                cleared_tool_returns=0,
                compacted=False,
                skip_reason="not_smaller",
                estimated_tokens_before=47,
                estimated_tokens_candidate=826,
            ),
            (
                "Compaction skipped: the replacement would not reduce estimated context. "
                "History unchanged."
            ),
        ),
        (
            CompactionSummary(
                thread_id="t1",
                messages_before=4,
                messages_after=4,
                cleared_tool_returns=0,
                compacted=False,
            ),
            "Session t1 is already compact (4 messages).",
        ),
        (
            CompactionSummary(
                thread_id="t1",
                messages_before=16,
                messages_after=16,
                cleared_tool_returns=0,
                compacted=True,
            ),
            "Context compacted. Kept 16 messages.",
        ),
        (
            CompactionSummary(
                thread_id="t1",
                messages_before=30,
                messages_after=17,
                cleared_tool_returns=0,
                compacted=True,
            ),
            "Compacted t1 from 30 to 17 messages.",
        ),
    ],
)
async def test_tui_slash_command_router_compact_outcomes(
    summary: CompactionSummary, expected_notice: str
) -> None:
    router = SlashCommandRouter()
    runtime = cast("AgentRuntime", _StubCompactRuntime(summary))

    action = await router.dispatch(
        "/compact",
        runtime=runtime,
        current_model="test:model",
        current_thread_id="t1",
    )

    assert action.notice == expected_notice
    assert action.is_error is False
    assert action.hydrate_thread is False
    assert action.clear_transcript is False


@pytest.mark.integration
async def test_remote_http_runtime_rejects_oversized_manual_compaction(tmp_path: Path) -> None:
    def _oversized(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("Summary of prior context. " * 120)])

    settings = PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "http.db",
        no_plugins=True,
    )
    store = create_step_store(settings)
    history: list[ModelMessage] = [
        message
        for i in range(15)
        for message in (
            ModelRequest(parts=[UserPromptPart(f"ask {i}")]),
            ModelResponse(parts=[TextPart(f"reply {i}")]),
        )
    ]
    await store.register_run(
        RunRecord(run_id="seed-http", conversation_id="t-http", agent_name="py", metadata={})
    )
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id="seed-http",
            step_index=0,
            messages=history,
            conversation_id="t-http",
            agent_name="py",
            state="complete",
        )
    )

    local = LocalRuntime(
        settings,
        model=FunctionModel(_oversized, profile=ModelProfile(context_window=260)),
        step_store=store,
    )
    app = create_http_app(local)
    async with local:
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client:
            raw = await client.post("/sessions/t-http/compact", json={})
            assert raw.status_code == 200
            payload = raw.json()
            assert payload["compacted"] is False
            assert payload["skip_reason"] == "not_smaller"

        remote = RemoteHttpRuntime("http://testserver", transport=transport)
        async with remote:
            summary = await remote.compact_session("t-http")
            assert summary.compacted is False
            assert summary.skip_reason == "not_smaller"
            assert summary.estimated_tokens_before is not None
            assert summary.estimated_tokens_candidate is not None
            assert summary.estimated_tokens_candidate > summary.estimated_tokens_before
            assert await load_thread_history(store, "t-http") == history
