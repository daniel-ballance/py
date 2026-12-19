"""In-process runtime reload and `self_reload` agent tool handoff helpers."""

from collections.abc import AsyncIterator, Awaitable, Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Literal

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.toolsets import FunctionToolset

from py_agent.config import PySettings, load_settings
from py_agent.core.agent import supported_reasoning_levels
from py_agent.plugins import PluginRegistry, register_builtin_plugins
from py_agent.protocol import ModelCatalogEntry, ReloadRequest, ReloadSummary, SessionSummary
from py_agent.providers import discover_model_catalog_async


class LocalRuntimeCatalog:
    """Model discovery, reload, and session metadata collaborator for LocalRuntime."""

    def __init__(
        self,
        *,
        get_settings: Callable[[], PySettings],
        rename_fn: Callable[[str, str], Awaitable[SessionSummary]],
        delete_fn: Callable[[str], Awaitable[bool]],
        reload_fn: Callable[[], Awaitable[ReloadSummary]],
    ) -> None:
        self._get_settings = get_settings
        self._rename_fn = rename_fn
        self._delete_fn = delete_fn
        self._reload_fn = reload_fn
        self._force_next_refresh = False

    async def list_models(self) -> list[ModelCatalogEntry]:
        """Return selectable models auto-discovered from signed-in providers + API keys."""
        force = self._force_next_refresh
        self._force_next_refresh = False
        catalog = await discover_model_catalog_async(
            self._get_settings(),
            force_refresh=force,
        )
        return [
            ModelCatalogEntry(
                spec=item.spec,
                provider=item.provider,
                model_id=item.model_id,
                available=item.available,
                source=item.source,
                reasoning_levels=list(supported_reasoning_levels(item.spec)),
                context_window=item.context_window,
            )
            for item in catalog
        ]

    async def rename_session(self, thread_id: str, label: str) -> SessionSummary:
        """Persist a display name for the thread and update in-memory label cache."""
        return await self._rename_fn(thread_id, label)

    async def delete_session(self, thread_id: str) -> bool:
        """Hide a persisted session thread from interactive session lists."""
        return await self._delete_fn(thread_id)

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

    def pop(self, thread_id: str) -> ReloadRequest | None:
        """Pop and return any pending reload request for thread_id."""
        return self._pending.pop(thread_id, None)

    def discard(self, thread_id: str) -> None:
        """Drop any pending reload request when a turn is cancelled or fails."""
        self._pending.pop(thread_id, None)


@dataclass(kw_only=True)
class SelfReload(AbstractCapability[None]):
    """First-class deferred capability exposing `self_reload` for live agent iteration."""

    queue: SelfReloadQueue
    id: str | None = "self_reload"
    description: str | None = (
        "Reload Py config, skills, YAML agents, plugins, and context in-place "
        "(or restart the Py process) after edits and automatically continue."
    )
    defer_loading: bool = True

    def get_toolset(self) -> FunctionToolset[None]:
        """Return the toolset providing the `self_reload` tool inside Code Mode."""
        queue = self.queue
        toolset: FunctionToolset[None] = FunctionToolset(id="self_reload")

        @toolset.tool_plain
        def self_reload(
            continuation: str,
            reason: str | None = None,
            expected_tools: list[str] | None = None,
            mode: Literal["reload", "restart"] = "reload",
        ) -> str:
            """Reload Py resources in-place or restart the process, then continue.

            Call after saving changes and running checks. Preserves conversation history.
            Use `mode="reload"` (default) for instant in-process reload, or `mode="restart"`
            to restart Py after editing Py's own Python source code.
            """
            cleaned_cont = continuation.strip()
            if len(cleaned_cont) == 0:
                msg = "Provide a non-empty continuation instruction."
                raise ValueError(msg)
            cleaned_reason = (
                reason.strip() if reason is not None and len(reason.strip()) > 0 else None
            )
            cleaned_tools = [t.strip() for t in (expected_tools or []) if len(t.strip()) > 0]
            queue.enqueue(
                ReloadRequest(
                    continuation=cleaned_cont,
                    reason=cleaned_reason,
                    expected_tools=list(dict.fromkeys(cleaned_tools)),
                    mode=mode,
                )
            )
            return (
                f"Self-{mode} queued. Conversation preserved. After this turn settles, "
                "Py will reload resources, verify expected tools, and automatically continue."
            )

        _ = self_reload
        return toolset


def rebuild_settings_and_plugins(
    current_settings: PySettings,
    current_plugins: PluginRegistry,
) -> tuple[PySettings, PluginRegistry]:
    """Reload TOML/env settings and refresh plugins via any attached bootstrap reload hook."""
    refreshed = load_settings(workspace=current_settings.resolved_workspace)
    if current_settings.session_db is not None and refreshed.session_db is None:
        refreshed = refreshed.model_copy(update={"session_db": current_settings.session_db})
    if current_settings.plan_db is not None and refreshed.plan_db is None:
        refreshed = refreshed.model_copy(update={"plan_db": current_settings.plan_db})
    rebuilt = current_plugins.reload(refreshed)
    disabled = set(refreshed.disabled_plugins)
    enabled_builtins = [name for name in refreshed.enabled_plugins if name not in disabled]
    register_builtin_plugins(rebuilt, enabled_builtins)
    return refreshed, rebuilt
