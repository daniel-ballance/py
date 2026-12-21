"""In-process runtime reload and `self_reload` agent tool handoff helpers."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Generator, Mapping
from contextlib import AbstractAsyncContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace

from ag_ui.core import BaseEvent, CustomEvent, EventType
from pydantic_ai import CancellationToken

from py_agent.config import PySettings, load_settings
from py_agent.config.providers import (
    canonical_model_spec,
    canonical_provider,
    model_provider,
    provider_label,
)
from py_agent.core.agent import apply_agent_spec_to_settings, resolve_agent_spec
from py_agent.core.agent.builder import AgentBindings
from py_agent.core.agent.providers import reasoning_levels_for
from py_agent.core.session.questions import InteractiveTurn
from py_agent.plugins import PluginRegistry
from py_agent.plugins.workspace_files import workspace_paths
from py_agent.protocol import (
    EVENT_RELOAD_REQUESTED,
    ApprovalReply,
    CheckpointRef,
    ConcurrentRunError,
    ForkResult,
    ModelCatalogEntry,
    PanelView,
    PluginChanges,
    QuestionReply,
    ReloadRequest,
    ReloadSummary,
    SessionInfo,
    SessionSummary,
)
from py_agent.providers import CatalogModel, discover_model_catalog, discover_model_catalog_async


def _catalog_entry(item: CatalogModel) -> ModelCatalogEntry:
    details = item.metadata
    return ModelCatalogEntry(
        spec=item.spec,
        provider=provider_label(item.provider),
        model_id=item.model_id,
        available=item.available,
        source=item.source,
        reasoning_levels=list(reasoning_levels_for(item.spec, details)),
        context_window=item.context_window,
        max_context_window=details.max_context_window if details else None,
        fast_supported=details.fast_supported if details else None,
        fast_mode=item.fast_mode,
        daybreak_available=details.daybreak_available if details else None,
    )


@dataclass(frozen=True, slots=True)
class CatalogHooks:
    """Runtime callbacks supplied to LocalRuntimeCatalog."""

    is_busy: Callable[[str], bool]
    get_bindings: Callable[[], AgentBindings]
    rename_fn: Callable[[str, str], Awaitable[SessionSummary]]
    delete_fn: Callable[[str], Awaitable[bool]]
    reload_fn: Callable[[], Awaitable[ReloadSummary]]
    panel_write_fn: Callable[[str], AbstractAsyncContextManager[object]]
    latest_checkpoint_fn: Callable[[str], Awaitable[CheckpointRef | None]]
    fork_checkpoint_fn: Callable[[str, CheckpointRef, str | None], Awaitable[ForkResult]]


class InteractiveTurns:
    """Registry of live interactive turns shared by LocalRuntime and LocalRuntimeCatalog."""

    def __init__(self) -> None:
        self._active: dict[str, InteractiveTurn] = {}

    def start(self, thread_id: str) -> InteractiveTurn:
        turn = InteractiveTurn()
        self._active[thread_id] = turn
        return turn

    def end(self, thread_id: str) -> None:
        if (turn := self._active.pop(thread_id, None)) is not None:
            turn.cancel()

    def get(self, thread_id: str) -> InteractiveTurn:
        if (turn := self._active.get(thread_id)) is None:
            msg = "No interactive turn is active in this conversation."
            raise LookupError(msg)
        return turn


class LocalRuntimeCatalog:
    """Model discovery, reload, and session metadata collaborator for LocalRuntime."""

    def __init__(self, hooks: CatalogHooks, *, interactions: InteractiveTurns) -> None:
        self.provider: str | None = None
        self._interactions = interactions
        self._is_busy = hooks.is_busy
        self._get_bindings = hooks.get_bindings
        self._rename_fn = hooks.rename_fn
        self._delete_fn = hooks.delete_fn
        self._reload_fn = hooks.reload_fn
        self._panel_write_fn = hooks.panel_write_fn
        self._latest_checkpoint_fn = hooks.latest_checkpoint_fn
        self._fork_checkpoint_fn = hooks.fork_checkpoint_fn
        self._force_next_refresh = False
        self._model_entries: dict[str, ModelCatalogEntry] = {}

    @property
    def model_entries(self) -> Mapping[str, ModelCatalogEntry]:
        """Return the latest discovered catalog entries keyed by canonical spec."""
        return self._model_entries

    def _interaction(self, thread_id: str) -> InteractiveTurn:
        return self._interactions.get(thread_id)

    async def answer_question(self, thread_id: str, reply: QuestionReply) -> None:
        self._interaction(thread_id).answer(reply)

    async def answer_approval(self, thread_id: str, reply: ApprovalReply) -> None:
        self._interaction(thread_id).decide(reply)

    async def workspace_paths(self, token: str | None = None) -> list[str]:
        root = self._get_bindings().providers.settings.resolved_workspace
        return await asyncio.to_thread(workspace_paths, root, token)

    async def _run_panel_write(
        self, thread_id: str, call: Callable[[], Awaitable[PanelView]]
    ) -> PanelView:
        panel_busy = "Wait for this turn to finish; session is busy."
        if self._is_busy(thread_id):
            raise ConcurrentRunError(panel_busy)
        try:
            async with self._panel_write_fn(thread_id):
                return await call()
        except ConcurrentRunError as exc:
            raise ConcurrentRunError(panel_busy) from exc

    async def session_panel(self, plugin: str, thread_id: str, argument: str = "") -> PanelView:
        if not thread_id.strip():
            msg = "No active session."
            raise ValueError(msg)
        bindings = self._get_bindings()
        providers = bindings.providers
        for item in providers.registry.plugins:
            if item.name == plugin and item.panel is not None:
                ctx = providers.registry.context_for(item, providers.settings)
                bound = replace(ctx, session=bindings.extensions.get(plugin))
                if argument and not item.panel.live_commands:
                    return await self._run_panel_write(
                        thread_id,
                        lambda i=item, b=bound: i.session_panel(b, thread_id, argument),
                    )
                return await item.session_panel(bound, thread_id, argument)
        msg = f"Unknown session panel: {plugin}"
        raise LookupError(msg)

    def _offered(self, catalog: list[CatalogModel]) -> list[CatalogModel]:
        """Skip other providers for a one-provider agent: profiling them imports their SDKs."""
        if self.provider is None:
            return catalog
        scope = canonical_provider(self.provider)
        return [item for item in catalog if model_provider(item.spec) == scope]

    def cached_models(self) -> list[ModelCatalogEntry] | None:
        """Read known models locally. Plugins with their own catalogs need live discovery."""
        providers = self._get_bindings().providers
        if any(plugin.models is not None for plugin in providers.custom.values()):
            return None
        catalog = discover_model_catalog(providers.settings, subscriptions=providers.subscriptions)
        return [_catalog_entry(item) for item in self._offered(catalog)]

    async def list_models(self) -> list[ModelCatalogEntry]:
        """Return selectable models auto-discovered from signed-in providers + API keys."""
        force = self._force_next_refresh
        self._force_next_refresh = False
        providers = self._get_bindings().providers
        settings = providers.settings
        catalog = await discover_model_catalog_async(
            settings, force_refresh=force, subscriptions=providers.subscriptions
        )
        providers.metadata = {item.spec: item.metadata for item in catalog if item.metadata}
        by_spec = {item.spec: _catalog_entry(item) for item in self._offered(catalog)}
        for extension in providers.custom.values():
            if extension.models is not None:
                for entry in await extension.models(force):
                    prefix = entry.spec.partition(":")[0]
                    if (
                        not entry.spec.endswith(f":{entry.model_id}")
                        or prefix.partition("@")[0].lower() != extension.prefix
                        or entry.provider.lower() != extension.prefix
                    ):
                        msg = f"Model {entry.spec} does not belong to {extension.prefix}."
                        raise ValueError(msg)
                    window = settings.context_window(entry.spec)
                    by_spec[entry.spec] = (
                        entry.model_copy(update={"context_window": window})
                        if window is not None
                        else entry
                    )
        self._model_entries = {
            canonical_model_spec(entry.spec): entry for entry in by_spec.values()
        }
        return list(by_spec.values())

    async def rename_session(self, thread_id: str, label: str) -> SessionSummary:
        """Persist a display name for the thread and update in-memory label cache."""
        return await self._rename_fn(thread_id, label)

    async def delete_session(self, thread_id: str) -> bool:
        """Hide a persisted session thread from interactive session lists."""
        return await self._delete_fn(thread_id)

    async def latest_checkpoint(self, thread_id: str) -> CheckpointRef | None:
        """Return the latest settled checkpoint for `thread_id`, or None if none exists."""
        return await self._latest_checkpoint_fn(thread_id)

    async def fork_checkpoint(
        self,
        thread_id: str,
        checkpoint: CheckpointRef,
        *,
        label: str | None = None,
    ) -> ForkResult:
        """Fork `thread_id` from an exact settled CheckpointRef."""
        return await self._fork_checkpoint_fn(thread_id, checkpoint, label)

    async def reload(self) -> ReloadSummary:
        """Reload settings, skills, agents, plugins, live models, and rebuild the agent."""
        self._force_next_refresh = True
        return await self._reload_fn()


class SelfReloadQueue:
    """Thread-scoped queue recording pending `self_reload` requests during active turns."""

    def __init__(self) -> None:
        self._active_thread: ContextVar[str | None] = ContextVar("py_reload_thread", default=None)
        self._pending: dict[str, ReloadRequest] = {}

    @contextmanager
    def bind_thread(self, thread_id: str) -> Generator[None]:
        """Bind the active thread_id for tool invocations inside a turn."""
        token = self._active_thread.set(thread_id)
        try:
            yield
        finally:
            self._active_thread.reset(token)

    async def iter_bound[T](self, thread_id: str, stream: AsyncIterator[T]) -> AsyncIterator[T]:
        """Iterate an async stream with thread_id bound per-step without crossing yield."""
        while True:
            with self.bind_thread(thread_id):
                try:
                    item = await anext(stream)
                except StopAsyncIteration:
                    return
            yield item

    def enqueue(self, request: ReloadRequest) -> None:
        """Record a pending reload request for the currently executing thread."""
        thread_id = self._active_thread.get()
        if thread_id is None:
            msg = "self_reload can only be called during an active interactive turn."
            raise RuntimeError(msg)
        if thread_id in self._pending:
            msg = "A self_reload is already queued for this turn."
            raise RuntimeError(msg)
        self._pending[thread_id] = request

    def event_for(
        self, thread_id: str, event: BaseEvent, token: CancellationToken
    ) -> CustomEvent | None:
        if event.type == EventType.RUN_ERROR:
            self.discard(thread_id)
            return None
        if event.type != EventType.RUN_FINISHED or token.cancelled:
            return None
        pending = self.pop(thread_id)
        return (
            None
            if pending is None
            else CustomEvent(name=EVENT_RELOAD_REQUESTED, value=pending.model_dump(mode="json"))
        )

    def pop(self, thread_id: str) -> ReloadRequest | None:
        """Pop and return any pending reload request for thread_id."""
        return self._pending.pop(thread_id, None)

    def discard(self, thread_id: str) -> None:
        """Drop any pending reload request when a turn is cancelled or fails."""
        self._pending.pop(thread_id, None)


def rebuild_settings_and_plugins(
    current_settings: PySettings,
    current_plugins: PluginRegistry,
) -> tuple[PySettings, PluginRegistry]:
    """Reload TOML/env settings and refresh plugins via any attached bootstrap reload hook."""
    refreshed = load_settings(
        workspace=current_settings.resolved_workspace,
        project_trusted=current_settings.project_trusted,
        cli_overrides=current_settings.cli_overrides,
    )
    if current_settings.no_plugins:
        refreshed = refreshed.model_copy(update={"no_plugins": True})
    if current_settings.session_db is not None:
        refreshed = refreshed.model_copy(update={"session_db": current_settings.session_db})
    if current_settings.plan_db is not None and refreshed.plan_db is None:
        refreshed = refreshed.model_copy(update={"plan_db": current_settings.plan_db})
    rebuilt = current_plugins.reload(refreshed)
    if current_settings.active_agent is not None:
        spec = resolve_agent_spec(
            refreshed, current_settings.active_agent, extra_dirs=rebuilt.agent_dirs
        )
        refreshed = apply_agent_spec_to_settings(refreshed, spec).model_copy(
            update=current_settings.cli_overrides
        )
    if current_plugins.validate_reload is not None:
        current_plugins.validate_reload(rebuilt, refreshed)
    return refreshed, rebuilt


def reload_summary(
    info: SessionInfo, model_count: int, settings: PySettings, changes: PluginChanges
) -> ReloadSummary:
    return ReloadSummary(
        skills_count=info.skills_count,
        agents_count=len(info.available_agents),
        models_count=model_count,
        plugins=[row.name for row in info.plugin_inventory if row.state == "enabled"],
        plugin_changes=changes,
        tool_names=list(info.tool_names),
        nested_tool_names=info.nested_tool_names,
        deferred_capabilities=info.deferred_capabilities,
        native_tool_names=info.native_tool_names,
        model=settings.model,
        theme=settings.theme,
        scoped_models=list(settings.scoped_models),
    )
