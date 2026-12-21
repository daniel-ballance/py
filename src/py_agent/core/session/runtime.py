"""In-process AG-UI 1.0 session runtime backed by Pydantic AI and StepPersistence."""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from types import TracebackType
from typing import Self
from uuid import uuid4

from ag_ui.core import BaseEvent, EventType, MessagesSnapshotEvent
from pydantic_ai import Agent, ModelMessage, UsageLimits
from pydantic_ai.models import Model
from pydantic_ai_harness.step_persistence import StepStore

from py_agent.config import PySettings
from py_agent.core.agent import build_agent, discover_agent_specs
from py_agent.core.agent.builder import AgentBindings
from py_agent.core.agent.native_history import restore_transcript
from py_agent.core.agent.providers import ProviderBindings
from py_agent.core.session.agui import (
    AG_UI_PROTOCOL_VERSION,
    PyAGUIAdapter,
    build_run_input,
    dump_snapshot,
)
from py_agent.core.session.costs import SessionCosts
from py_agent.core.session.interrupted import PartialTurn
from py_agent.core.session.previews import index_steer
from py_agent.core.session.reload import (
    LocalRuntimeCatalog,
    SelfReloadQueue,
    rebuild_settings_and_plugins,
    reload_summary,
)
from py_agent.core.session.steering import LocalTurnControl, Steering
from py_agent.core.session.store import (
    compact_thread_history,
    create_step_store,
    delete_thread,
    fork_thread_history,
    load_thread_history,
    rename_thread,
    summarize_sessions,
)
from py_agent.core.session.turn_models import TurnModels, turn_settings
from py_agent.plugins import PluginRegistry
from py_agent.plugins.builtin import resolve_registry
from py_agent.plugins.builtin.recall_store import Log, discard_log, session_log
from py_agent.plugins.builtin.skills import SkillIndex
from py_agent.plugins.registry import panel_specs
from py_agent.protocol import (
    CompactionSummary,
    ConcurrentRunError,
    ForkResult,
    ReloadSummary,
    RunRequest,
    SessionInfo,
    SessionSummary,
    SkillSummary,
)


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
        self._settings = settings
        self._plugins = resolve_registry(settings, plugins)
        self._explicit_model = model
        self._allow_self_reload = allow_self_reload
        self._entered = False
        self._reload_queue = SelfReloadQueue()
        self._step_store = step_store if step_store is not None else create_step_store(settings)
        self._session_db = str(settings.resolved_session_db) if step_store is None else None
        self._work_log = session_log(self._session_db)
        self._bindings, self._agent = self._construct_agent(settings, self._plugins)
        self._skills = SkillIndex(settings, self._plugins)
        self._override_models = TurnModels(self._bindings, explicit=model is not None)
        self._thread_labels: dict[str, str] = {}
        self._previews: dict[str, str] = {}
        self._costs = SessionCosts(self._session_db)
        self._catalog = LocalRuntimeCatalog(
            is_busy=lambda thread: thread in self._turns or thread in self._compacting,
            get_bindings=lambda: self._bindings,
            rename_fn=self._rename_session_impl,
            delete_fn=self._delete_session_impl,
            reload_fn=self._reload_impl,
        )

    def _construct_agent(
        self, settings: PySettings, plugins: PluginRegistry
    ) -> tuple[AgentBindings, Agent[None, str]]:
        bindings = AgentBindings(
            ProviderBindings(settings, plugins),
            work_log=self._work_log,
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
        """Exit the underlying Pydantic AI agent and close cached override models."""
        cleanup = self._cleanup()
        self._entered = False
        await cleanup.__aexit__(exc_type, exc_val, exc_tb)

    def _cleanup(self) -> AsyncExitStack:
        cleanup = AsyncExitStack()
        if self._entered:
            cleanup.push_async_exit(self._agent.__aexit__)
        cleanup.push_async_exit(self._override_models.__aexit__)
        cleanup.push_async_callback(self._bindings.close)
        return cleanup

    def session_info(self, thread_id: str) -> SessionInfo:
        """Return runtime status and model-specific reasoning levels for interface chrome."""
        specs = discover_agent_specs(self._settings, extra_dirs=self._plugins.agent_dirs)
        tools = self._bindings.tools.by_thread.get(thread_id, self._bindings.tools.initial)
        levels = list(self._bindings.providers.reasoning_levels(self._settings.model))
        effort = self._bindings.built_reasoning_label
        bg = self._bindings.background
        return SessionInfo(
            background_compaction=bg.stats(thread_id) if bg is not None else None,
            thread_id=thread_id,
            model=self._settings.model,
            workspace=str(self._settings.resolved_workspace),
            session_db=self._session_db,
            skills_count=len(self._skills.names),
            skills_enabled=self._skills.enabled,
            tool_model=self._override_models.observed.get(thread_id),
            tool_names=tools.declared,
            nested_tool_names=tools.nested,
            deferred_capabilities=tools.deferred,
            native_tool_names=tools.native,
            tool_notes=tools.notes,
            plugin_inventory=self._plugins.inventory.rows,
            reasoning_effort=effort,
            reasoning_levels=levels,
            agent_name=self._settings.active_agent or "py",
            available_agents=[spec.name for spec in specs],
            session_label=self._thread_labels.get(thread_id),
            session_cost_usd=self._costs.get(thread_id),
            panels=panel_specs(self._plugins),
        )

    async def run_stream(self, request: RunRequest, /) -> AsyncIterator[BaseEvent]:
        """Run one agent turn on the thread and yield AG-UI 1.0 events."""
        thread = request.thread_id
        if thread in self._turns or thread in self._compacting:
            msg = f"Thread '{thread}' already has an active run."
            raise ConcurrentRunError(msg)
        self._turns[thread] = steering = Steering(
            mode=self._settings.steering_mode,
            model=request.model_override or self._settings.model,
            run_id=request.run_id,
            workspace=self._settings.resolved_workspace,
        )
        finished, partial = False, PartialTurn()
        async with AsyncExitStack() as resources:
            try:
                async with self._bindings.wal.initial_read():
                    history = await load_thread_history(self._step_store, thread)
                await resources.enter_async_context(self._bindings.wal.hold())
                turn = self._catalog.start_interaction(thread) if request.interactive else None
                panels = tuple(p.events for p in panel_specs(self._plugins).values() if p.events)
                adapter = PyAGUIAdapter(
                    interaction=turn,
                    agent=self._agent,
                    run_input=await build_run_input(request, self._settings.resolved_workspace),
                    ag_ui_version=AG_UI_PROTOCOL_VERSION,
                    include_usage=True,
                    panel_events=panels,
                )
                capabilities = turn.capabilities(self._plugins, self._settings) if turn else []
                capabilities.append(steering)
                raw_stream = adapter.run_stream(
                    conversation_id=thread,
                    message_history=history,
                    model=await self._override_models.for_turn(request),
                    model_settings=turn_settings(request),
                    usage_limits=UsageLimits(request_limit=self._settings.request_limit),
                    cancellation_token=steering.token,
                    capabilities=capabilities,
                )
                if turn is not None and self._bindings.interactive_approvals:
                    raw_stream = turn.with_approvals(raw_stream)
                async for event in self._reload_queue.iter_bound(thread, raw_stream):
                    partial.observe(event)
                    finished = event.type == EventType.RUN_FINISHED and not steering.token.cancelled
                    if ev := self._reload_queue.event_for(thread, event, steering.token):
                        yield ev
                    if finished and steering.delivered is not None:
                        await index_steer(self._step_store, thread, steering.delivered)
                    yield steering.project(event)
            finally:
                try:
                    if steering.token.cancelled:
                        await partial.save(self._step_store, thread, request.prompt)
                finally:
                    if not finished:
                        self._bindings.discard_compaction(thread)
                    self._catalog.end_interaction(thread)
                    self._reload_queue.discard(thread)
                    del self._turns[thread]
                    await self._costs.refresh(self._step_store, thread, turn_ended=True)

    async def list_sessions(self) -> list[SessionSummary]:
        async with self._bindings.wal.initial_read():
            sessions = await summarize_sessions(self._step_store, previews=self._previews)
        self._thread_labels.update({s.thread_id: s.label for s in sessions if s.label is not None})
        return sessions

    async def new_session(self) -> str:
        """Generate a new unique thread identifier."""
        return f"py-{uuid4().hex[:12]}"

    async def load_messages_snapshot(self, thread_id: str) -> MessagesSnapshotEvent:
        """Convert persisted thread history into an AG-UI 1.0 MessagesSnapshotEvent."""
        if thread_id not in self._thread_labels:
            await self.list_sessions()
        history = await load_thread_history(self._step_store, thread_id)
        if thread_id not in self._turns:
            await self._costs.refresh(self._step_store, thread_id)
        return dump_snapshot(await restore_transcript(self._step_store, history or []))

    async def compact_session(
        self,
        thread_id: str,
        *,
        keep_recent_messages: int | None = None,
        focus: str | None = None,
        model_override: str | None = None,
        fast_mode: bool | None = None,
    ) -> CompactionSummary:
        """Exclusive with turns and reloads, including over HTTP."""
        self._require_idle(thread_id)
        self._compacting.add(thread_id)
        self._bindings.discard_compaction(thread_id)
        try:
            override = model_override if model_override != self._settings.model else None
            model = await self._override_models.acquire(override, fast_mode=fast_mode)
            return await compact_thread_history(
                self._step_store,
                thread_id,
                model=model or self._agent.model or self._settings.model,
                keep_recent_messages=keep_recent_messages,
                focus=focus,
                extensions=self._bindings.sessions,
            )
        finally:
            self._compacting.remove(thread_id)

    async def fork_session(
        self,
        thread_id: str,
        *,
        run_id: str | None = None,
        label: str | None = None,
    ) -> ForkResult:
        """Fork a persisted session checkpoint into a new child branch thread."""

        async def initialize(target: str, messages: list[ModelMessage]) -> Log | None:
            current = run_id is None and thread_id not in self._turns
            for extension in self._bindings.sessions:
                await extension.fork_session(thread_id, target, messages, current=current)
            return self._work_log if "recall" in self._plugins.names else None

        return await fork_thread_history(
            self._step_store, thread_id, run_id=run_id, label=label, initialize=initialize
        )

    def list_skills(self) -> list[str]:
        return list(self._skills.names)

    async def list_skill_summaries(self) -> list[SkillSummary]:
        return await self._skills.summaries()

    async def render_skill_prompt(self, skill_name: str, arguments: str = "") -> str:
        return await self._skills.render(skill_name, arguments)

    async def _rename_session_impl(self, thread_id: str, label: str) -> SessionSummary:
        summary = await rename_thread(self._step_store, thread_id, label)
        if summary.label is not None:
            self._thread_labels[thread_id] = summary.label
        return summary

    async def _delete_session_impl(self, thread_id: str) -> bool:
        self._require_idle(thread_id)
        self._bindings.discard_compaction(thread_id)
        self._thread_labels.pop(thread_id, None)
        await self._costs.discard(thread_id)
        self._override_models.observed.pop(thread_id, None)
        self._bindings.tools.by_thread.pop(thread_id, None)
        deleted = await delete_thread(self._step_store, thread_id)
        if deleted:
            await discard_log(self._work_log, thread_id)
            for extension in self._bindings.sessions:
                await extension.delete_session(thread_id)
        return deleted

    async def _reload_impl(self) -> ReloadSummary:
        if self._turns or self._compacting:
            msg = "Cannot reload while an agent run is active."
            raise ConcurrentRunError(msg)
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
        self._skills, self._override_models = SkillIndex(new_settings, new_plugins), new_overrides
        await cleanup.aclose()
        info, models = self.session_info(""), await self._catalog.list_models()
        return reload_summary(info, len(models), new_settings, changes)

    @property
    def catalog(self) -> LocalRuntimeCatalog:
        """Return the model-discovery and session-metadata collaborator."""
        return self._catalog
