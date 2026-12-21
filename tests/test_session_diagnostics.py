"""End-to-end local, delegated, remote HTTP, and TUI `/session` diagnostics tests."""

from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
from pydantic_ai import ModelMessage, ModelSettings, RunContext
from pydantic_ai.messages import CompactionPart, ModelResponse
from pydantic_ai.models import ModelRequestParameters, StreamedResponse
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.sub_agents import DelegationTasks

from py_agent.config import PySettings
from py_agent.core.agent.diagnostics import _resolve_target
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.session.export import SessionStatsContext, format_session_stats
from py_agent.interfaces.tui.transcript.widgets import Composer, StatusBar, SystemNoticeCard
from py_agent.protocol import CacheDrop, CacheStats, RunRequest, SessionInfo, WorkDiagnostics


class _ScriptedCacheModel(FunctionModel):
    def __init__(self, script: list[tuple[int, int]]) -> None:
        super().__init__(
            stream_function=self._respond,
            model_name="anthropic:claude-test",
            profile=ModelProfile(
                context_window=10_000,
                default_cache_retention=timedelta(minutes=5),
                supports_compaction_on_demand=True,
                compaction_instructions="replaces_prompt",
            ),
        )
        self._script = script
        self._index = 0

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[object] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        read, write = self._script[min(self._index, len(self._script) - 1)]
        self._index += 1
        async with super().request_stream(
            messages, model_settings, model_request_parameters, run_context
        ) as response:
            response.usage.cache_read_tokens = read
            response.usage.cache_write_tokens = write
            response.usage.input_tokens = read + write + 200
            yield response

    async def compact_messages(
        self, request_context: object, *, instructions: str | None = None
    ) -> ModelResponse:
        _ = (request_context, instructions)
        return ModelResponse(
            parts=[CompactionPart(provider_name=self.system, encrypted_content="summary")],
            provider_name=self.system,
        )

    async def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        _ = (messages, info)
        yield "ok"


def test_format_session_stats_renders_all_drop_reasons_and_delegated_scope(tmp_path: Path) -> None:
    diagnostics = (
        WorkDiagnostics(
            scope="parent",
            cache=(
                CacheStats(
                    model="anthropic:claude-sonnet-4",
                    reused_tokens=1_000,
                    last_drop=CacheDrop(
                        reason="compaction", previous_tokens=9_000, reused_tokens=1_000
                    ),
                ),
                CacheStats(
                    model="openai:gpt-5",
                    reused_tokens=None,
                    last_drop=CacheDrop(
                        reason="likely_expiry", previous_tokens=8_000, reused_tokens=0
                    ),
                ),
            ),
            claimed=3,
            ready_at_claim=2,
            misses=1,
            evictions=1,
        ),
        WorkDiagnostics(
            scope="delegated",
            cache=(
                CacheStats(
                    model="anthropic:claude-haiku-4",
                    reused_tokens=2_000,
                    last_drop=CacheDrop(
                        reason="unexplained", previous_tokens=6_000, reused_tokens=2_000
                    ),
                ),
                CacheStats(
                    model="unknown",
                    reused_tokens=None,
                    last_drop=CacheDrop(reason="unknown", previous_tokens=5_000, reused_tokens=0),
                ),
            ),
            claimed=1,
            ready_at_claim=0,
            misses=2,
            evictions=0,
        ),
    )
    ctx = SessionStatsContext(
        thread_id="t1",
        label=None,
        workspace=str(tmp_path),
        db_path="Managed by runtime",
        model="anthropic:claude-sonnet-4",
        reasoning="low",
        agent_name="py",
        completed_turns=3,
        input_tokens=10_000,
        output_tokens=1_000,
        cached_tokens=8_000,
        context_used=4_000,
        context_window=200_000,
        tools_pending=True,
        diagnostics=diagnostics,
    )
    rendered = format_session_stats(ctx)
    assert (
        "Cache:     (anthropic) claude-sonnet-4 · reused 1.0k · drop 9.0k -> 1.0k (compaction)"
        in rendered
    )
    assert "Cache:     (openai) gpt-5 · reused unknown · drop 8.0k -> 0 (likely expiry)" in rendered
    assert "Speculative reads: claimed 3 (2 ready) · misses 1 · evictions 1" in rendered
    expected_deleg = (
        "Delegated cache: (anthropic) claude-haiku-4 · reused 2.0k "
        "· drop 6.0k -> 2.0k (unexplained)"
    )
    assert expected_deleg in rendered
    assert "Delegated cache: unknown · reused unknown · drop 5.0k -> 0 (unknown)" in rendered
    assert "Delegated speculative reads: claimed 1 (0 ready) · misses 2 · evictions 0" in rendered


def test_protocol_diagnostics_accept_forward_compatible_extra_fields(tmp_path: Path) -> None:
    payload = {
        "thread_id": "t-compat",
        "model": "anthropic:claude-sonnet-4",
        "workspace": str(tmp_path),
        "skills_count": 0,
        "diagnostics": [
            {
                "scope": "parent",
                "future_metric": 42,
                "cache": [
                    {
                        "model": "anthropic:claude-sonnet-4",
                        "reused_tokens": 4096,
                        "extra_cache_field": True,
                        "last_drop": {
                            "reason": "likely_expiry",
                            "previous_tokens": 8192,
                            "reused_tokens": 1024,
                            "extra_drop_field": "ignored",
                        },
                    }
                ],
                "claimed": 1,
                "ready_at_claim": 1,
                "misses": 0,
                "evictions": 0,
            }
        ],
    }
    info = SessionInfo.model_validate(payload)
    assert len(info.diagnostics) == 1
    assert info.diagnostics[0].cache[0].last_drop is not None
    assert info.diagnostics[0].cache[0].last_drop.reason == "likely_expiry"


@pytest.mark.integration
async def test_local_and_remote_session_views_show_compaction_drop_and_quiet_footer(
    tmp_path: Path,
) -> None:
    model = _ScriptedCacheModel([(0, 8_000), (8_000, 1_000), (1_000, 500)])
    settings = PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "diag.db",
        enabled_plugins=(),
    )
    local = LocalRuntime(settings, model=model)
    async with local:
        for prompt in ("first", "second"):
            events = [
                ev async for ev in local.run_stream(RunRequest(thread_id="t1", prompt=prompt))
            ]
            assert events
        summary = await local.compact_session("t1")
        assert summary.compacted
        events = [ev async for ev in local.run_stream(RunRequest(thread_id="t1", prompt="after"))]
        assert events

        local_info = local.session_info("t1")
        assert len(local_info.diagnostics) == 1
        cache_entry = local_info.diagnostics[0].cache[0]
        assert cache_entry.model == "anthropic:claude-test"
        assert cache_entry.reused_tokens == 1_000
        assert cache_entry.last_drop == CacheDrop(
            reason="compaction", previous_tokens=9_000, reused_tokens=1_000
        )

        http_app = create_http_app(local)
        transport = httpx2.ASGITransport(app=http_app)
        async with RemoteHttpRuntime("http://testserver", transport=transport) as remote:
            await remote.catalog.refresh_session_info("t1")
            remote_info = remote.session_info("t1")
            assert remote_info.diagnostics == local_info.diagnostics

            tui = PyApp(remote, settings, thread_id="t1")
            async with tui.run_test(size=(60, 18)) as pilot:
                await pilot.pause()
                tui.query_one(Composer).load_text("/session")
                await pilot.press("enter")
                await pilot.pause()
                notices = [str(card.render()) for card in tui.query(SystemNoticeCard)]
                session_card = notices[-1]
                assert "drop 9.0k -> 1.0k (compaction)" in " ".join(session_card.split())
                footer = str(tui.query_one(StatusBar).render())
                assert "compaction" not in footer
                assert "Speculative" not in footer

        assert await local.catalog.delete_session("t1")
        assert local.session_info("t1").diagnostics == ()


@pytest.mark.integration
async def test_reload_preserves_diagnostics_and_fork_starts_empty(tmp_path: Path) -> None:
    model = _ScriptedCacheModel([(0, 8_000), (8_000, 1_000)])
    settings = PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "reload.db",
        enabled_plugins=(),
    )
    async with LocalRuntime(settings, model=model) as local:
        events = [ev async for ev in local.run_stream(RunRequest(thread_id="r1", prompt="hi"))]
        assert events
        before = local.session_info("r1").diagnostics
        assert len(before) == 1
        await local.catalog.reload()
        assert local.session_info("r1").diagnostics == before
        forked = await local.fork_session("r1")
        assert local.session_info(forked.thread_id).diagnostics == ()


def test_resolve_target_handles_missing_owner_and_grandchild_lineage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = RunContext(
        deps=None, model=TestModel(), usage=RunUsage(), conversation_id="child-conv", run_id="r-gc"
    )
    monkeypatch.setattr(DelegationTasks, "child_id", staticmethod(lambda: "grandchild-1"))
    monkeypatch.setattr(DelegationTasks, "current", staticmethod(lambda: None))
    assert _resolve_target(ctx) is None

    parent_rec = SimpleNamespace(id="child-1", parent_id=None, conversation_id="root-thread")
    grand_rec = SimpleNamespace(
        id="grandchild-1", parent_id="child-1", conversation_id="child-conv"
    )
    orphan_rec = SimpleNamespace(id="orphan-1", parent_id="missing-parent", conversation_id="x")
    unreg_rec = SimpleNamespace(id="unregistered", parent_id=None, conversation_id="fallback")
    fake_owner = SimpleNamespace(
        records={"child-1": parent_rec, "grandchild-1": grand_rec, "orphan-1": orphan_rec},
        delegation_of={"r-gc": grand_rec, "r-orphan": orphan_rec, "r-unreg": unreg_rec}.get,
    )
    monkeypatch.setattr(DelegationTasks, "current", staticmethod(lambda: fake_owner))
    assert _resolve_target(ctx) == ("root-thread", "delegated", "grandchild-1")
    orphan_ctx = RunContext(
        deps=None, model=TestModel(), usage=RunUsage(), conversation_id="c", run_id="r-orphan"
    )
    assert _resolve_target(orphan_ctx) == ("x", "delegated", "orphan-1")
    unreg_ctx = RunContext(
        deps=None, model=TestModel(), usage=RunUsage(), conversation_id="c", run_id="r-unreg"
    )
    assert _resolve_target(unreg_ctx) == ("fallback", "delegated", "unregistered")

    empty_owner = SimpleNamespace(records={}, delegation_of=lambda _run_id: None)
    monkeypatch.setattr(DelegationTasks, "current", staticmethod(lambda: empty_owner))
    assert _resolve_target(ctx) is None


@pytest.mark.integration
async def test_delegated_child_work_stays_isolated_from_parent_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "empty_home"))

    class _DelegationCacheModel(FunctionModel):
        def __init__(self) -> None:
            super().__init__(
                stream_function=self._stream,
                model_name="anthropic:claude-deleg",
                profile=ModelProfile(default_cache_retention=timedelta(minutes=5)),
            )
            self._parent_step = 0
            self._child_step = 0

        @asynccontextmanager
        async def request_stream(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
            run_context: RunContext[object] | None = None,
        ) -> AsyncGenerator[StreamedResponse]:
            is_child = DelegationTasks.child_id() is not None
            if is_child:
                self._child_step += 1
                read, write = (0, 3_000) if self._child_step == 1 else (3_000, 500)
            else:
                self._parent_step += 1
                read, write = (0, 8_000) if self._parent_step == 1 else (8_000, 1_000)
            async with super().request_stream(
                messages, model_settings, model_request_parameters, run_context
            ) as response:
                response.usage.cache_read_tokens = read
                response.usage.cache_write_tokens = write
                response.usage.input_tokens = read + write + 100
                yield response

        async def _stream(
            self, messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | DeltaToolCalls]:
            if DelegationTasks.child_id() is not None:
                yield "child done"
                return
            tool_names = [t.name for t in info.function_tools]
            if "load_capability" in tool_names and len(messages) == 1:
                yield {
                    0: DeltaToolCall(
                        name="load_capability",
                        json_args='{"id": "sub_agents"}',
                    )
                }
                return
            if "delegate_task" in tool_names and len(messages) == 3:
                yield {
                    0: DeltaToolCall(
                        name="delegate_task",
                        json_args='{"agent_name": "self", "task": "child-task"}',
                    )
                }
                return
            yield "parent done"

    settings = PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "deleg.db",
        enabled_plugins=("subagents",),
    )
    async with LocalRuntime(settings, model=_DelegationCacheModel()) as runtime:
        events = [ev async for ev in runtime.run_stream(RunRequest(thread_id="d1", prompt="go"))]
        assert events
        info = runtime.session_info("d1")
        by_scope = {row.scope: row for row in info.diagnostics}
        assert set(by_scope) == {"parent", "delegated"}
        assert by_scope["parent"].cache[0].reused_tokens == 8_000
        assert by_scope["parent"].cache[0].last_drop is None
        assert by_scope["delegated"].cache[0].reused_tokens == 0
        assert by_scope["delegated"].cache[0].last_drop is None
