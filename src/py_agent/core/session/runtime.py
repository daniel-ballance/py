"""In-process AG-UI 1.0 session runtime backed by Pydantic AI and StepPersistence."""

from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from contextvars import ContextVar
from types import TracebackType
from typing import Self
from uuid import uuid4

from ag_ui.core import BaseEvent, MessagesSnapshotEvent
from pydantic_ai import Agent
from pydantic_ai.models import Model
from pydantic_ai_harness.step_persistence import StepStore

from py_agent import protocol
from py_agent.config import PySettings
from py_agent.core.agent import build_agent
from py_agent.core.agent.builder import AgentBindings
from py_agent.core.agent.diagnostics import SessionDiagnosticsStore
from py_agent.core.agent.native_history import restore_transcript
from py_agent.core.agent.providers import ProviderBindings
from py_agent.core.session import compaction, reload, repl_lifecycle, store, turn
from py_agent.core.session.agui import dump_snapshot
from py_agent.core.session.branching import ForkContext, fork_session_checkpoint
from py_agent.core.session.checkpoints import latest_checkpoint_ref
from py_agent.core.session.costs import SessionCosts
from py_agent.core.session.guarded_store import create_runtime_stores, has_session_db
from py_agent.core.session.info import SessionInfoInputs, build_session_info
from py_agent.core.session.reload import rebuild_settings_and_plugins
from py_agent.core.session.steering import LocalTurnControl
from py_agent.core.session.store import compact_thread_history, delete_thread, load_thread_history
from py_agent.core.session.turn_models import TurnModels
from py_agent.core.session.writer_recovery import RecoveryContext, recover_if_abandoned
from py_agent.core.session.writers import WriterLease
from py_agent.plugins import PluginRegistry
from py_agent.plugins.builtin import resolve_registry
from py_agent.plugins.builtin.recall_store import session_log
from py_agent.plugins.builtin.skills import SkillIndex


class LocalRuntime(LocalTurnControl):
    """Runs the Pydantic AI agent in-process and streams AG-UI 1.0 events."""

    def __init__(
        self,
        settings: PySettings,
        *,
        plugins: PluginRegistry | None = None,
        model: Model | str | None = None,
        step_store: StepStore | None = None,
        allow_self_reload: bool = True,
    ) -> None:
        super().__init__()
        self._settings, self._plugins = settings, resolve_registry(settings, plugins)
        self._explicit_model, self._allow_self_reload = model, allow_self_reload
        self._entered, self._instance_id = False, uuid4().hex
        self._reload_queue = reload.SelfReloadQueue()
        self._interactions = reload.InteractiveTurns()
        self._step_store, self._raw_step_store, self._session_db, self._writers = (
            create_runtime_stores(settings, step_store)
        )
        self._work_log = session_log(self._session_db)
        self._diagnostics = SessionDiagnosticsStore()
        self._repl_tracker = repl_lifecycle.ReplSessionTracker()
        self._bindings, self._agent = self._construct_agent(settings, self._plugins)
        self._skills = SkillIndex(settings, self._plugins)
        self._override_models = TurnModels(self._bindings, explicit=model is not None)
        self._thread_labels, self._previews = dict[str, str](), dict[str, str]()
        self._costs = SessionCosts(self._session_db)
        self._compaction_permit: ContextVar[WriterLease | None] = ContextVar(
            "py_compact", default=None
        )
        self._catalog = reload.LocalRuntimeCatalog(
            reload.CatalogHooks(
                self._is_local_busy,
                lambda: self._bindings,
                self._rename_session_impl,
                self._delete_session_impl,
                self._reload_impl,
                lambda tid: turn.exclusive_write_scope(
                    self._claim_env(), tid, kind="panel", clear_pending=False
                ),
                lambda tid: latest_checkpoint_ref(
                    self._raw_step_store, tid, session_db=self._session_db
                ),
                lambda tid, cp, lbl: fork_session_checkpoint(
                    self._fork_context(), tid, checkpoint=cp, label=lbl
                ),
            ),
            interactions=self._interactions,
        )

    def _claim_env(self) -> turn.ExclusiveClaimEnv:
        rec = RecoveryContext(
            self._step_store,
            self._raw_step_store,
            self._writers,
            self._instance_id,
            self._bindings.sessions,
            self._repl_tracker.on_claim(self._bindings.tools.repl_store),
        )
        return turn.ExclusiveClaimEnv(rec, self._active_permits)

    def _turn_context(self) -> turn.TurnContext:
        return turn.TurnContext(
            self._settings,
            self._plugins,
            self._bindings,
            self._agent,
            self._claim_env(),
            self._override_models,
            self._reload_queue,
            self._interactions,
            self._costs,
            self._turns,
            self._catalog.model_entries,
            load_thread_history,
        )

    def _construct_agent(
        self, settings: PySettings, plugins: PluginRegistry
    ) -> tuple[AgentBindings, Agent[None, str]]:
        bindings = AgentBindings(
            ProviderBindings(settings, plugins),
            diagnostics=self._diagnostics,
            work_log=self._work_log,
            recall_store=self._raw_step_store,
            session_database=self._session_db,
            request_reload=self._reload_queue.enqueue if self._allow_self_reload else None,
        )
        return bindings, build_agent(
            settings,
            model=self._explicit_model,
            step_store=self._step_store,
            plugins=plugins,
            bindings=bindings,
        )

    async def __aenter__(self) -> Self:
        """Enter the underlying Pydantic AI agent to reuse provider HTTP clients."""
        await self._agent.__aenter__()
        await self._override_models.__aenter__()
        self._entered = True
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
        /,
    ) -> None:
        """Exit the underlying agent, close models, and release abandoned permits."""
        cleanup, self._entered = self._cleanup(), False
        try:
            await cleanup.__aexit__(exc_type, exc_val, exc_tb)
        finally:
            for permit in list(self._active_permits.values()):
                await self._writers.release(permit, clear_pending=False)
            self._active_permits.clear()

    def _cleanup(self) -> AsyncExitStack:
        cleanup = AsyncExitStack()
        if self._entered:
            cleanup.push_async_exit(self._agent.__aexit__)
        cleanup.push_async_exit(self._override_models.__aexit__)
        cleanup.callback(self._repl_tracker.clear, self._bindings.tools.repl_store)
        cleanup.push_async_callback(self._bindings.close)
        return cleanup

    def session_info(self, thread_id: str) -> protocol.SessionInfo:
        """Return runtime status and model-specific reasoning levels for interface chrome."""
        return build_session_info(
            thread_id,
            SessionInfoInputs(
                settings=self._settings,
                plugins=self._plugins,
                bindings=self._bindings,
                diagnostics=self._diagnostics,
                skills=self._skills,
                session_db=self._session_db,
                observed_models=self._override_models.observed,
                thread_labels=self._thread_labels,
                session_cost_usd=self._costs.get(thread_id),
            ),
        )

    async def run_stream(self, request: protocol.RunRequest, /) -> AsyncIterator[BaseEvent]:
        """Run one agent turn on the thread and yield AG-UI 1.0 events."""
        thread = request.thread_id
        self._require_idle(thread, run=True)
        steering = self._open_turn(request, self._settings)
        async with aclosing(turn.execute_turn(self._turn_context(), request, steering)) as events:
            async for event in events:
                yield event

    async def list_sessions(self) -> list[protocol.SessionSummary]:
        if not await has_session_db(self._session_db):
            return []
        async with self._bindings.wal.initial_read():
            sessions = await store.summarize_sessions(self._raw_step_store, previews=self._previews)
        self._thread_labels.update({s.thread_id: s.label for s in sessions if s.label is not None})
        return sessions

    async def new_session(self) -> str:
        """Generate a new unique thread identifier."""
        return f"py-{uuid4().hex[:12]}"

    async def load_messages_snapshot(self, thread_id: str) -> MessagesSnapshotEvent:
        """Convert persisted thread history into an AG-UI 1.0 MessagesSnapshotEvent."""
        if not await has_session_db(self._session_db):
            return dump_snapshot([])
        if not self._is_local_busy(thread_id):
            await recover_if_abandoned(self._claim_env().recovery, thread_id)
        if thread_id not in self._thread_labels:
            await self.list_sessions()
        history = await load_thread_history(self._raw_step_store, thread_id)
        if thread_id not in self._turns:
            await self._costs.refresh(self._raw_step_store, thread_id)
        return dump_snapshot(await restore_transcript(self._raw_step_store, history or []))

    @asynccontextmanager
    async def _compaction_scope(self, thread_id: str) -> AsyncGenerator[WriterLease]:
        self._require_idle(thread_id)
        async with turn.compaction_write_scope(
            self._claim_env(), thread_id, self._compacting, self._compaction_permit
        ) as permit:
            yield permit

    @asynccontextmanager
    async def enter_compaction(self, thread_id: str) -> AsyncGenerator[None]:
        """Acquire exclusive compaction ownership before emitting interface progress."""
        async with self._compaction_scope(thread_id):
            yield

    async def compact_session(
        self,
        thread_id: str,
        *,
        keep_recent_messages: int | None = None,
        focus: str | None = None,
        model_override: str | None = None,
        fast_mode: bool | None = None,
    ) -> protocol.CompactionSummary:
        """Exclusive with turns and reloads, including across processes and over HTTP."""
        async with AsyncExitStack() as stack:
            permit = self._compaction_permit.get()
            if permit is None or permit.thread_id != thread_id:
                permit = await stack.enter_async_context(self._compaction_scope(thread_id))
            env = compaction.CompactionRequestEnv(
                self._step_store,
                self._bindings,
                self._override_models,
                self._settings.model,
                self._agent.model,
                compact_thread_history,
            )
            opts = compaction.CompactionRunOptions(
                keep_recent_messages, focus, model_override, fast_mode
            )
            summary = await compaction.run_fenced_compaction(env, thread_id, permit, options=opts)
            if summary.compacted:
                self._diagnostics.mark_compacted(thread_id)
            return summary

    def _fork_context(self) -> ForkContext:
        log = self._work_log if "recall" in self._plugins.names else None
        return ForkContext(
            self._step_store,
            self._raw_step_store,
            self._writers,
            self._instance_id,
            self._bindings.sessions,
            log,
            self._is_local_busy,
            self._bindings.tools.repl_store.discard,
        )

    async def fork_session(
        self, thread_id: str, *, run_id: str | None = None, label: str | None = None
    ) -> protocol.ForkResult:
        """Fork a persisted session checkpoint into a new child branch thread."""
        return await fork_session_checkpoint(
            self._fork_context(), thread_id, run_id=run_id, label=label
        )

    def list_skills(self) -> list[str]:
        return list(self._skills.names)

    async def list_skill_summaries(self) -> list[protocol.SkillSummary]:
        return await self._skills.summaries()

    async def render_skill_prompt(self, skill_name: str, arguments: str = "") -> str:
        return await self._skills.render(skill_name, arguments)

    async def _rename_session_impl(self, thread_id: str, label: str) -> protocol.SessionSummary:
        summary = await store.rename_thread(self._raw_step_store, thread_id, label)
        if summary.label is not None:
            self._thread_labels[thread_id] = summary.label
        return summary

    async def _delete_session_impl(self, thread_id: str) -> bool:
        self._require_idle(thread_id)
        async with turn.exclusive_write_scope(
            self._claim_env(), thread_id, kind="delete", clear_pending=True
        ):
            self._bindings.discard_thread(thread_id)
            self._thread_labels.pop(thread_id, None)
            await self._costs.discard(thread_id)
            self._override_models.observed.pop(thread_id, None)
            try:
                return await store.delete_thread_and_state(
                    self._step_store,
                    thread_id,
                    work_log=self._work_log,
                    extensions=self._bindings.sessions,
                    delete_fn=delete_thread,
                )
            finally:
                self._repl_tracker.discard(thread_id, self._bindings.tools.repl_store)

    async def _reload_impl(self) -> protocol.ReloadSummary:
        if self._reloading or self._turns or self._compacting or self._active_permits:
            msg = "Cannot reload while an agent run is active."
            raise protocol.ConcurrentRunError(msg)
        self._reloading = True
        try:
            new_settings, new_plugins = rebuild_settings_and_plugins(self._settings, self._plugins)
            bindings, new_agent = self._construct_agent(new_settings, new_plugins)
            new_overrides = TurnModels(bindings, explicit=self._explicit_model is not None)
            if self._entered:
                await new_agent.__aenter__()
                await new_overrides.__aenter__()
            changes = new_plugins.inventory.changes_from(self._plugins.inventory)
            cleanup = self._cleanup()
            self._plugins.adopt(new_plugins, new_settings)
            self._settings, self._bindings, self._agent = new_settings, bindings, new_agent
            self._skills = SkillIndex(new_settings, new_plugins)
            self._override_models = new_overrides
            await cleanup.aclose()
            info, models = self.session_info(""), await self._catalog.list_models()
            return reload.reload_summary(info, len(models), new_settings, changes)
        finally:
            self._reloading = False

    @property
    def catalog(self) -> reload.LocalRuntimeCatalog:
        """Return the model-discovery and session-metadata collaborator."""
        return self._catalog
