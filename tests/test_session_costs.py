"""Footer spend: API-rate pricing, lifetime parent cost across compaction, and resume."""

import asyncio
import sqlite3
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from ag_ui.core import RunFinishedEvent, TextMessageContentEvent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord, SqliteStepStore
from textual.app import App

from py_agent.config import PySettings
from py_agent.config.providers import price_provider
from py_agent.core.session import LocalRuntime
from py_agent.core.session.costs import SessionCosts
from py_agent.core.session.interrupted import PartialTurn
from py_agent.interfaces.tui.chrome.chrome import FooterRenderData, build_footer_content
from py_agent.interfaces.tui.transcript.widgets import StatusBar, StatusSnapshot
from py_agent.plugins.pricing import messages_cost, response_cost
from py_agent.protocol import RunRequest

_MODEL = "claude-opus-5-5"


def _response(text: str, minute: int, *, provider: str = "anthropic") -> ModelResponse:
    return ModelResponse(
        parts=[TextPart(text)],
        usage=RequestUsage(input_tokens=100_000, output_tokens=10_000),
        model_name=_MODEL,
        provider_name=provider,
        timestamp=datetime(2026, 12, 1, 12, minute, tzinfo=UTC),
        provider_response_id=f"resp-{text}",
    )


def test_subscription_responses_price_at_public_api_rates() -> None:
    assert price_provider("chatgpt") == price_provider("openai-codex") == "openai"
    assert price_provider("claude") == "anthropic"
    api = response_cost(_response("a", 0))
    assert api > 0
    assert response_cost(_response("a", 0, provider="claude")) == api
    for twin_5_6, twin_5_5 in (
        ("claude-opus-5-6", "claude-opus-5-5"),
        ("claude-sonnet-5-6", "claude-sonnet-5-5"),
    ):
        expected = response_cost(replace(_response("a", 0), model_name=twin_5_5))
        assert expected > 0
        assert response_cost(replace(_response("a", 0), model_name=twin_5_6)) == expected
        assert (
            response_cost(replace(_response("a", 0, provider="claude"), model_name=twin_5_6))
            == expected
        )
    unknown = ModelResponse(parts=[TextPart("x")], model_name="not-a-real-model-xyz")
    assert response_cost(unknown) == 0.0
    bad_usage = replace(
        _response("a", 0), model_name="claude-opus-5-6", usage=RequestUsage(input_tokens=-1)
    )
    assert response_cost(bad_usage) == 0.0
    assert messages_cost([ModelRequest(parts=[UserPromptPart("hi")]), _response("a", 0)]) == api


async def _save(store: SqliteStepStore, run_id: str, messages: list[ModelMessage]) -> None:
    await store.register_run(RunRecord(run_id=run_id, conversation_id="t", agent_name="py"))
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id=run_id,
            step_index=0,
            messages=messages,
            conversation_id="t",
            agent_name="py",
            state="complete",
        )
    )


async def test_lifetime_cost_survives_compaction_without_double_counting(tmp_path: Path) -> None:
    store = SqliteStepStore(database=tmp_path / "sessions.db")
    ask = ModelRequest(parts=[UserPromptPart("go")])
    first, second = _response("one", 1), _response("two", 2)
    unit = response_cost(first)
    await _save(store, "r1", [ask, first])
    await _save(store, "r2", [ask, first, ask, second])
    costs = SessionCosts()
    assert costs.get("t") is None
    assert await costs.refresh(store, "t") == 2 * unit
    await _save(store, "r3", [ModelRequest(parts=[UserPromptPart("summary")]), second, ask])
    assert await costs.refresh(store, "t") == 2 * unit, "compacted repeat was charged again"
    third = _response("three", 3)
    await _save(store, "r4", [ask, second, ask, third])
    assert await costs.refresh(store, "t") == 3 * unit
    costs.forget("t")
    assert costs.get("t") is None


async def test_runtime_reports_parent_cost_after_turns_and_on_resume(tmp_path: Path) -> None:
    async def stream(messages, info) -> AsyncIterator[str]:
        yield "priced reply"

    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    model = FunctionModel(stream_function=stream, model_name=_MODEL)
    async with LocalRuntime(settings, model=model) as runtime:
        assert runtime.session_info("t").session_cost_usd is None
        async for _ in runtime.run_stream(RunRequest(thread_id="t", prompt="hello")):
            pass
        spent = runtime.session_info("t").session_cost_usd
        assert spent is not None
        assert spent > 0
    async with LocalRuntime(settings, model=model) as resumed:
        assert resumed.session_info("t").session_cost_usd is None
        await resumed.load_messages_snapshot("t")
        assert resumed.session_info("t").session_cost_usd == spent


def _footer(**changes: object) -> FooterRenderData:
    data = FooterRenderData(
        workspace="/workspace/demo",
        model="claude:claude-opus-5-5",
        reasoning="low",
        thread_id="t-1",
        running=True,
        input_tokens=5_120,
        output_tokens=900,
        cached_input_tokens=4_096,
        context_fraction=0.10,
        context_window_tokens=200_000,
        queued_count=0,
    )
    return replace(data, **changes)


def test_footer_shows_spend_like_pi_and_plugin_status_before_the_run_state() -> None:
    plain = build_footer_content(_footer(), width=100).plain
    assert "$" not in plain
    assert plain.splitlines()[0].endswith("▸ running… · t-1")
    status = "subagents ▸ 1 · ✓ 2 · $0.012"
    content = build_footer_content(_footer(status=status, cost_usd=0.2345), width=100)
    top, bottom = content.plain.splitlines()
    assert top.endswith(f"{status} · ▸ running… · t-1")
    assert bottom.startswith("↑5.1k ↓900 R4.1k $0.234 (sub) 10.0%/200k")
    check = content.plain.index("✓")
    assert any(s.start <= check < s.end and s.style == "#9ece6a" for s in content.spans)
    api = build_footer_content(_footer(model="anthropic:claude-opus-5-5", cost_usd=1.5), width=100)
    assert "$1.500 10.0%" in api.plain


@pytest.mark.tui
async def test_status_bar_adds_plugin_spend_to_the_session_total() -> None:
    bar = StatusBar(plugin_status=lambda: "subagents ✓ 1 · $0.100", plugin_cost=lambda: 0.1)
    app = App()
    async with app.run_test(size=(120, 10)):
        await app.mount(bar)
        snapshot = StatusSnapshot(
            model="claude:claude-opus-5-5",
            thread_id="t-1",
            running=False,
            input_tokens=10,
            output_tokens=5,
            skills_count=0,
            session_cost_usd=0.25,
        )
        bar.refresh_status(snapshot)
        top, bottom = str(bar.render()).splitlines()
        assert top.endswith("subagents ✓ 1 · $0.100 · idle · t-1")
        assert "$0.350 (sub)" in bottom


async def test_storage_errors_after_a_turn_never_strand_the_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = asyncio.Event()

    async def stream(messages, info) -> AsyncIterator[str]:
        yield "partial"
        await gate.wait()
        yield " done"

    async def locked(*_args: object, **_kwargs: object) -> None:
        msg = "database is locked"
        raise sqlite3.OperationalError(msg)

    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    model = FunctionModel(stream_function=stream, model_name=_MODEL)
    async with LocalRuntime(settings, model=model) as runtime:
        monkeypatch.setattr(SessionCosts, "_scan", locked)
        gate.set()
        events = [e async for e in runtime.run_stream(RunRequest(thread_id="t", prompt="one"))]
        assert isinstance(events[-1], RunFinishedEvent)
        assert runtime.session_info("t").session_cost_usd == 0.0

        gate.clear()
        monkeypatch.setattr(PartialTurn, "save", locked)
        turn = runtime.run_stream(RunRequest(thread_id="t", prompt="two"))

        async def cancel_midway() -> None:
            async for event in turn:
                if isinstance(event, TextMessageContentEvent):
                    runtime.cancel("t")

        with pytest.raises(sqlite3.OperationalError):
            await cancel_midway()
        gate.set()
        last = [e async for e in runtime.run_stream(RunRequest(thread_id="t", prompt="three"))]
        assert isinstance(last[-1], RunFinishedEvent)
