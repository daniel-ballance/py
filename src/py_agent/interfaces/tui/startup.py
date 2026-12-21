"""Non-blocking TUI startup hydration with staleness guards and clean cancellation."""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from dataclasses import dataclass

from textual.app import App
from textual.containers import VerticalScroll

from py_agent.config import PySettings
from py_agent.interfaces.tui.banner import WelcomeBanner
from py_agent.interfaces.tui.composer import Composer
from py_agent.interfaces.tui.file_index import location_to_offset, runtime_paths
from py_agent.interfaces.tui.lifecycle import MountContext, hydrate_mounted_session
from py_agent.interfaces.tui.selection import TuiSessionState
from py_agent.interfaces.tui.slash_menu import SlashCommandMenu, build_slash_command_specs
from py_agent.interfaces.tui.stream import TranscriptStreamController
from py_agent.plugins import TuiExtension
from py_agent.protocol import AgentRuntime, ModelCatalogEntry, SessionInfo

logger = logging.getLogger(__name__)
_BACKGROUND_ERRORS = (TimeoutError, OSError, RuntimeError, ValueError, LookupError)


@dataclass(slots=True)
class StartupHost:
    """Host references required to hydrate catalogs and panels after mount."""

    app: App[str | None]
    runtime: AgentRuntime
    state: TuiSessionState
    stream: TranscriptStreamController
    slash_menu: SlashCommandMenu
    contributions: Sequence[TuiExtension]
    refresh_status: Callable[[], None]
    refresh_panels: Callable[[], Awaitable[None]]


def _refilter_active_menu(app: App[str | None], slash_menu: SlashCommandMenu) -> None:
    """Refresh inline completions for text already typed without touching the composer."""
    if not app.is_running or len(app.screen_stack) != 1:
        return
    composers = app.query(Composer)
    if len(composers) == 0:
        return
    composer = composers.first()
    if len(composer.text) == 0:
        return
    offset = location_to_offset(composer.text, composer.cursor_location)
    slash_menu.update_filter(composer.text, cursor_offset=offset)


class TuiStartupHydrator:
    """Run slow model discovery and completion catalogs after mount with cancellation."""

    def __init__(self, host: StartupHost) -> None:
        self._host = host
        self._model_generation = 0
        self._catalog_generation = 0
        self._models_task: asyncio.Task[list[ModelCatalogEntry] | None] | None = None
        self._catalog_tasks: set[asyncio.Task[None]] = set()
        self._closed = False

    async def mount(
        self,
        settings: PySettings,
        transcript: VerticalScroll,
        banner: WelcomeBanner,
        *,
        initial_thread_requested: bool,
    ) -> None:
        """Seed immediate mount state, focus the composer, then launch background hydration."""
        h = self._host
        info = await hydrate_mounted_session(
            MountContext(
                runtime=h.runtime,
                settings=settings,
                state=h.state,
                stream=h.stream,
                transcript=transcript,
                banner=banner,
                slash_menu=h.slash_menu,
                available_themes=list(h.app.available_themes),
                contributions=h.contributions,
                initial_thread_requested=initial_thread_requested,
            )
        )
        h.refresh_status()
        h.app.query_one("#composer", Composer).focus()
        self.start(info, banner)

    def start(self, info: SessionInfo, banner: WelcomeBanner) -> None:
        """Launch independent background hydration tasks after composer focus."""
        if self._closed:
            return
        self._cancel_pending_sync()
        self._model_generation += 1
        self._catalog_generation += 1
        model_gen = self._model_generation
        catalog_gen = self._catalog_generation
        session_id = self._host.state.turn_state.session_id
        self._models_task = asyncio.create_task(self._refresh_models(model_gen))
        self._spawn(self._refresh_workspace_files(catalog_gen, info, banner))
        self._spawn(self._refresh_skills(catalog_gen, info))
        self._spawn(self._refresh_sessions(catalog_gen))
        self._spawn(self._refresh_panels(catalog_gen, session_id))

    async def refresh_models(self) -> list[ModelCatalogEntry]:
        """Coalesce with an in-flight startup discovery or fetch an authoritative model list."""
        if self._models_task is not None and not self._models_task.done():
            models = await self._models_task
            if models is not None:
                return models
        self._model_generation += 1
        generation = self._model_generation
        models = await self._host.runtime.catalog.list_models()
        if self._is_models_current(generation):
            self._apply_models(models)
        return models

    async def invalidate(self) -> None:
        """Cancel in-flight mount tasks and bump generations before reload replaces state."""
        tasks = self._cancel_pending_sync()
        self._model_generation += 1
        self._catalog_generation += 1
        if len(tasks) > 0:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def cancel_all(self) -> None:
        """Stop and await all background hydration tasks before shutting down the runtime."""
        self._closed = True
        await self.invalidate()

    def _spawn(self, coro: Coroutine[object, object, None]) -> None:
        task = asyncio.create_task(coro)
        self._catalog_tasks.add(task)
        task.add_done_callback(self._catalog_tasks.discard)

    def _cancel_pending_sync(self) -> list[asyncio.Task[object]]:
        tasks: list[asyncio.Task[object]] = []
        if self._models_task is not None and not self._models_task.done():
            self._models_task.cancel()
            tasks.append(self._models_task)
        self._models_task = None
        for task in list(self._catalog_tasks):
            if not task.done():
                task.cancel()
                tasks.append(task)
        self._catalog_tasks.clear()
        return tasks

    def _is_models_current(self, generation: int) -> bool:
        return (
            not self._closed and generation == self._model_generation and self._host.app.is_running
        )

    def _is_catalog_current(self, generation: int) -> bool:
        return (
            not self._closed
            and generation == self._catalog_generation
            and self._host.app.is_running
        )

    def _apply_models(self, models: list[ModelCatalogEntry]) -> None:
        h = self._host
        if len(models) == 0 and len(h.state.models_cache) > 0:
            return
        h.state.apply_models_catalog(models, h.stream)
        h.slash_menu.set_arg_candidates(
            "/model",
            [(m.spec, f"[{m.provider}] {m.model_id}") for m in h.state.models_cache],
        )
        h.refresh_status()
        _refilter_active_menu(h.app, h.slash_menu)

    async def _refresh_models(self, generation: int) -> list[ModelCatalogEntry] | None:
        try:
            models = await self._host.runtime.catalog.list_models()
        except _BACKGROUND_ERRORS:
            logger.debug("TUI background model discovery failed", exc_info=True)
            return None
        if not self._is_models_current(generation):
            return None
        self._apply_models(models)
        return self._host.state.models_cache

    async def _refresh_workspace_files(
        self, generation: int, info: SessionInfo, banner: WelcomeBanner
    ) -> None:
        try:
            files = await runtime_paths(self._host.runtime.catalog)
        except _BACKGROUND_ERRORS:
            logger.debug("TUI background workspace path scan failed", exc_info=True)
            return
        if not self._is_catalog_current(generation):
            return
        h = self._host
        h.state.workspace_files = files
        h.slash_menu.set_workspace_files(files)
        if banner.is_mounted:
            banner.refresh_banner(
                workspace=info.workspace,
                files=files,
                skills=h.runtime.list_skills(),
                plugins=[row.name for row in info.plugin_inventory if row.state == "enabled"],
            )
        _refilter_active_menu(h.app, h.slash_menu)

    async def _refresh_skills(self, generation: int, info: SessionInfo) -> None:
        try:
            skills = await self._host.runtime.list_skill_summaries()
        except _BACKGROUND_ERRORS:
            logger.debug("TUI background skill summary refresh failed", exc_info=True)
            return
        if not self._is_catalog_current(generation):
            return
        h = self._host
        h.slash_menu.set_commands(
            build_slash_command_specs(h.contributions, skills, skills_enabled=info.skills_enabled)
        )
        _refilter_active_menu(h.app, h.slash_menu)

    async def _refresh_sessions(self, generation: int) -> None:
        try:
            sessions = await self._host.runtime.list_sessions()
        except _BACKGROUND_ERRORS:
            logger.debug("TUI background session completion refresh failed", exc_info=True)
            return
        if not self._is_catalog_current(generation):
            return
        h = self._host
        h.slash_menu.set_arg_candidates(
            "/resume",
            [(s.thread_id, s.label or f"{s.run_count} run(s)") for s in sessions[:20]],
        )
        _refilter_active_menu(h.app, h.slash_menu)

    async def _refresh_panels(self, generation: int, session_id: str) -> None:
        if not self._is_catalog_current(generation):
            return
        if self._host.state.turn_state.session_id != session_id:
            return
        try:
            await self._host.refresh_panels()
        except _BACKGROUND_ERRORS:
            logger.debug("TUI background panel refresh failed", exc_info=True)
