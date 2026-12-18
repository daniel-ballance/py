"""In-process AG-UI 1.0 session runtime backed by Pydantic AI and StepPersistence."""

from collections.abc import AsyncIterator
from types import TracebackType
from typing import Self
from uuid import uuid4

from ag_ui.core import BaseEvent, MessagesSnapshotEvent, RunAgentInput, UserMessage
from pydantic_ai import Agent, CancellationToken, ModelSettings
from pydantic_ai.models import Model
from pydantic_ai_harness.step_persistence import StepStore

from py_agent.config import PySettings
from py_agent.core.agent import (
    build_agent,
    clamp_reasoning_for_model,
    discover_agent_specs,
    discover_skill_names,
    load_skill_catalog,
    reasoning_level_to_label,
    supported_reasoning_levels,
)
from py_agent.core.session.agui import PyAGUIAdapter
from py_agent.core.session.store import (
    compact_thread_history,
    create_step_store,
    fork_thread_history,
    load_thread_history,
    summarize_sessions,
)
from py_agent.plugins import PluginRegistry
from py_agent.protocol import (
    CompactionSummary,
    ConcurrentRunError,
    ForkResult,
    RunRequest,
    SessionInfo,
    SessionSummary,
    SkillSummary,
)
from py_agent.providers import resolve_model

AG_UI_PROTOCOL_VERSION = "1.0.0"


class LocalRuntime:
    """Runs the Pydantic AI agent in-process and streams AG-UI 1.0 events."""

    def __init__(
        self,
        settings: PySettings,
        *,
        plugins: PluginRegistry | None = None,
        model: Model | str | None = None,
        step_store: StepStore | None = None,
    ) -> None:
        self._settings = settings
        self._plugins = plugins if plugins is not None else PluginRegistry()
        self._step_store: StepStore = (
            step_store if step_store is not None else create_step_store(settings)
        )
        self._agent: Agent[None, str] = build_agent(
            settings,
            model=model,
            step_store=self._step_store,
            plugins=self._plugins,
        )
        self._skill_names = discover_skill_names(settings)
        self._active_tokens: dict[str, CancellationToken] = {}
        self._override_models: dict[str, Model] = {}

    async def __aenter__(self) -> Self:
        """Enter the underlying Pydantic AI agent to reuse provider HTTP clients."""
        await self._agent.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
        /,
    ) -> None:
        """Exit the underlying Pydantic AI agent and close cached override models."""
        for override_model in self._override_models.values():
            await override_model.__aexit__(exc_type, exc_val, exc_tb)
        self._override_models.clear()
        await self._agent.__aexit__(exc_type, exc_val, exc_tb)

    def session_info(self, thread_id: str) -> SessionInfo:
        """Return runtime status and model-specific reasoning levels for interface chrome."""
        available_agents = [spec.name for spec in discover_agent_specs(self._settings)]
        tool_names = ["run_code", *self._settings.shell_tools]
        if self._settings.enable_subagents and len(available_agents) > 0:
            tool_names.append("delegate_task")
        levels = list(supported_reasoning_levels(self._settings.model))
        effort = clamp_reasoning_for_model(
            self._settings.model,
            reasoning_level_to_label(self._settings.reasoning_effort),
        )
        return SessionInfo(
            thread_id=thread_id,
            model=self._settings.model,
            workspace=str(self._settings.resolved_workspace),
            skills_count=len(self._skill_names),
            tool_names=tool_names,
            reasoning_effort=effort,
            reasoning_levels=levels,
            agent_name=self._settings.active_agent or "py",
            available_agents=available_agents,
        )

    async def run_stream(self, request: RunRequest, /) -> AsyncIterator[BaseEvent]:
        """Run one agent turn on the thread and yield AG-UI 1.0 events."""
        if request.thread_id in self._active_tokens:
            msg = f"Thread '{request.thread_id}' already has an active run."
            raise ConcurrentRunError(msg)
        token = CancellationToken()
        self._active_tokens[request.thread_id] = token
        try:
            history = await load_thread_history(self._step_store, request.thread_id)
            run_id = request.run_id if request.run_id is not None else f"run-{uuid4().hex[:12]}"
            run_input = RunAgentInput(
                thread_id=request.thread_id,
                run_id=run_id,
                state=request.state,
                messages=[UserMessage(id=f"user-{uuid4().hex[:12]}", content=request.prompt)],
                tools=[],
                context=[],
                forwarded_props={},
            )
            adapter = PyAGUIAdapter(
                agent=self._agent,
                run_input=run_input,
                ag_ui_version=AG_UI_PROTOCOL_VERSION,
                include_usage=True,
            )
            model_settings = (
                ModelSettings(thinking=request.reasoning_effort)
                if request.reasoning_effort is not None
                else None
            )
            override_model: Model | str | None = None
            if request.model_override is not None:
                cached = self._override_models.get(request.model_override)
                if cached is not None:
                    override_model = cached
                else:
                    resolved = resolve_model(request.model_override, py_settings=self._settings)
                    if isinstance(resolved, Model):
                        self._override_models[request.model_override] = resolved
                    override_model = resolved
            async for event in adapter.run_stream(
                conversation_id=request.thread_id,
                message_history=history,
                model=override_model,
                model_settings=model_settings,
                cancellation_token=token,
            ):
                yield event
        finally:
            if self._active_tokens.get(request.thread_id) is token:
                self._active_tokens.pop(request.thread_id, None)

    def cancel(self, thread_id: str) -> bool:
        """Cancel the active run on the thread if one is running."""
        token = self._active_tokens.get(thread_id)
        if token is None:
            return False
        token.cancel()
        return True

    async def list_sessions(self) -> list[SessionSummary]:
        """List persisted conversation threads from StepPersistence."""
        return await summarize_sessions(self._step_store)

    async def new_session(self) -> str:
        """Generate a new unique thread identifier."""
        return f"py-{uuid4().hex[:12]}"

    async def load_messages_snapshot(self, thread_id: str) -> MessagesSnapshotEvent:
        """Convert persisted thread history into an AG-UI 1.0 MessagesSnapshotEvent."""
        history = await load_thread_history(self._step_store, thread_id)
        if history is None or len(history) == 0:
            return MessagesSnapshotEvent(messages=[])
        dumped = PyAGUIAdapter.dump_messages(history, ag_ui_version=AG_UI_PROTOCOL_VERSION)
        return MessagesSnapshotEvent(messages=dumped)

    async def compact_session(
        self,
        thread_id: str,
        *,
        keep_recent_messages: int = 6,
    ) -> CompactionSummary:
        """Compact older tool returns in persisted session history."""
        return await compact_thread_history(
            self._step_store,
            thread_id,
            keep_recent_messages=keep_recent_messages,
        )

    async def fork_session(
        self,
        thread_id: str,
        *,
        run_id: str | None = None,
        label: str | None = None,
    ) -> ForkResult:
        """Fork a persisted session checkpoint into a new child branch thread."""
        return await fork_thread_history(
            self._step_store,
            thread_id,
            run_id=run_id,
            label=label,
        )

    def list_skills(self) -> list[str]:
        """Return discovered skill names available to the agent."""
        return list(self._skill_names)

    async def list_skill_summaries(self) -> list[SkillSummary]:
        """Load skill definitions and return summary metadata for UI surfaces."""
        catalog = await load_skill_catalog(self._settings)
        summaries = [
            SkillSummary(
                name=skill.name,
                description=skill.description,
                user_invocable=skill.user_invocable,
            )
            for skill in catalog.skills
        ]
        self._skill_names = [item.name for item in summaries if item.user_invocable]
        return summaries

    async def render_skill_prompt(self, skill_name: str, arguments: str = "") -> str:
        """Render a user-invocable skill body with optional user arguments."""
        catalog = await load_skill_catalog(self._settings)
        for skill in catalog.skills:
            if skill.name == skill_name:
                if not skill.user_invocable:
                    msg = f"Skill '{skill_name}' is not user-invocable."
                    raise ValueError(msg)
                return skill.render(arguments)
        msg = f"Unknown skill: {skill_name}"
        raise LookupError(msg)
