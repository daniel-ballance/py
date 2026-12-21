"""Non-blocking TUI startup hydration with staleness guards and clean cancellation."""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from textual.app import App
from textual.containers import VerticalScroll
from textual.worker import Worker, WorkerCancelled

from py_agent.config import PySettings
from py_agent.interfaces.tui.chrome.banner import WelcomeBanner
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.input.file_index import location_to_offset, runtime_paths
from py_agent.interfaces.tui.input.slash_menu import SlashCommandMenu, build_slash_command_specs
from py_agent.interfaces.tui.modals.model_modal import ModelPickerModal
from py_agent.interfaces.tui.session.ops import CompletionCatalog, refresh_slash_completions
from py_agent.interfaces.tui.session.selection import TuiSessionState, clear_once
from py_agent.interfaces.tui.transcript.lifecycle import MountContext, hydrate_mounted_session
from py_agent.interfaces.tui.transcript.stream import TranscriptStreamController
from py_agent.plugins import TuiExtension
from py_agent.protocol import AgentRuntime, ModelCatalogEntry, ReloadSummary, SessionInfo

logger = logging.getLogger(__name__)
_STARTUP_GROUP = "startup-catalogs"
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
    composer = app.query_one("#composer", Composer)
    if len(composer.text) == 0:
        return
    offset = location_to_offset(composer.text, composer.cursor_location)
    slash_menu.update_filter(composer.text, cursor_offset=offset)


class TuiStartupHydrator:
    """Run slow model discovery and completion catalogs after mount with cancellation."""

    def __init__(self, host: StartupHost) -> None:
        self._host = host
        self._generation = 0
        self._models: Worker[list[ModelCatalogEntry] | None] | None = None

    async def mount(
        self,
        settings: PySettings,
        transcript: VerticalScroll,
        banner: WelcomeBanner,
        *,
        initial_thread_requested: bool,
        focus_composer: bool,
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
        if focus_composer or (len(h.app.screen_stack) == 1 and h.app.focused is None):
            h.app.query_one("#composer", Composer).focus()
        generation = self._generation
        self._models = h.app.run_worker(self._refresh_models(generation), group=_STARTUP_GROUP)
        for job in (
            self._refresh_workspace_files(generation, info, banner),
            self._refresh_skills(generation, info),
            self._refresh_sessions(generation),
            h.refresh_panels(),
        ):
            h.app.run_worker(job, group=_STARTUP_GROUP)

    async def populate_picker(self, modal: ModelPickerModal) -> None:
        """Refresh results while the picker owns its filter and dismissal."""
        models = await self.refresh_models()
        if modal.is_mounted:
            modal.set_models(models)

    async def refresh_models(self) -> list[ModelCatalogEntry]:
        """Share an in-flight startup lookup without cancelling it on picker dismissal."""
        worker = self._models
        if worker is not None and not worker.is_finished:
            try:
                models = await asyncio.shield(worker.wait())
            except WorkerCancelled:
                return self._host.state.models_cache
        else:
            models = await self._refresh_models(self._generation)
        if models is None:
            self._host.app.notify("Could not refresh models", severity="warning")
        return self._host.state.models_cache

    async def hydrate_reload(self, summary: ReloadSummary) -> SessionInfo:
        """Sync state, model catalog, workspace paths, and completions after runtime reload."""
        h = self._host
        st = h.state
        clear_once(st)
        info = h.runtime.session_info(st.turn_state.session_id)
        target = summary.model if st.model == st.base_model else st.model
        st.base_model = summary.model
        if st.reasoning_label == st.base_reasoning_label:
            st.reasoning_label = info.reasoning_effort
        st.base_reasoning_label = info.reasoning_effort
        st.scoped_models = tuple(summary.scoped_models)
        st.models_cache = await h.runtime.catalog.list_models()
        st.select(target, h.stream, fast_mode=st.fast_mode if target == st.model else None)
        st.workspace_files = await runtime_paths(h.runtime.catalog)
        skills = await h.runtime.list_skill_summaries()
        sessions = await h.runtime.list_sessions()
        h.slash_menu.set_commands(
            build_slash_command_specs(h.contributions, skills, skills_enabled=info.skills_enabled)
        )
        refresh_slash_completions(
            h.slash_menu,
            CompletionCatalog(
                models=st.models_cache,
                available_themes=list(h.app.available_themes),
                sessions=sessions,
                workspace_files=st.workspace_files,
            ),
        )
        return info

    async def invalidate(self) -> None:
        """Discard late results and finish any cancelled workers before replacing the runtime."""
        self._generation += 1
        self._models = None
        app = self._host.app
        workers = app.workers.cancel_group(app, _STARTUP_GROUP)
        await asyncio.gather(*(worker.wait() for worker in workers), return_exceptions=True)

    def _current(self, generation: int) -> bool:
        return generation == self._generation and self._host.app.is_running

    def _apply_models(self, models: list[ModelCatalogEntry]) -> None:
        h = self._host
        if len(models) == 0 and len(h.state.models_cache) > 0:
            return
        if (notice := h.state.apply_models_catalog(models, h.stream)) is not None:
            h.app.notify(notice, severity="warning")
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
        if not self._current(generation):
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
        if not self._current(generation):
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
        if not self._current(generation):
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
        if not self._current(generation):
            return
        h = self._host
        h.slash_menu.set_arg_candidates(
            "/resume",
            [(s.thread_id, s.label or f"{s.run_count} run(s)") for s in sessions[:20]],
        )
        _refilter_active_menu(h.app, h.slash_menu)
