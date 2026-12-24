"""Deferred local runtime boot coordinator for immediate composer interactivity."""

import asyncio
import contextlib
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
lazy import sqlite3

from textual.app import App
from textual.worker import Worker, WorkerCancelled

from py_agent.config import PySettings
from py_agent.interfaces.tui.boot import chrome
from py_agent.interfaces.tui.boot.startup import StartupHost as CatalogHost
from py_agent.interfaces.tui.boot.startup import TuiStartupHydrator
from py_agent.interfaces.tui.chrome.indicators import WorkingIndicator
from py_agent.interfaces.tui.input import steering
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.input.slash_menu import SlashCommandMenu, build_slash_command_specs
from py_agent.interfaces.tui.modals.model_modal import ModelPickerModal, ModelSelectionResult
from py_agent.interfaces.tui.session.commands import SlashCommandRouter
from py_agent.interfaces.tui.session.extensions import TuiExtensions
from py_agent.interfaces.tui.session.selection import TuiSessionState, clear_once, take_choice
from py_agent.interfaces.tui.session.turn_choice import (
    PendingSubmission,
    SubmittedPrompt,
    TurnChoice,
)
from py_agent.interfaces.tui.tools.shell_exec import BangShellBuffer
from py_agent.interfaces.tui.transcript.lifecycle import TranscriptScroll, TurnRunner
from py_agent.interfaces.tui.transcript.stream import TranscriptStreamController
from py_agent.interfaces.tui.transcript.widgets import WelcomeBanner
from py_agent.plugins import PluginRegistry
from py_agent.protocol import AgentRuntime, ReloadRequest
lazy from py_agent.interfaces.tui.modals.controller import ModalHost, TuiModalController

type LocalBootResult = tuple[AgentRuntime, PySettings, PluginRegistry]
type RuntimeLoader = Callable[[], Awaitable[LocalBootResult]]


@dataclass(frozen=True, slots=True)
class DeferredRuntime:
    """Explicit carrier for a deferred local runtime loader passed to PyApp."""

    load: RuntimeLoader


@dataclass(slots=True)
class StartupHost:
    """Mutable host references shared between PyApp and DeferredStartup."""

    app: App[str | None]
    runtime: AgentRuntime | None
    settings: PySettings
    plugins: PluginRegistry | None
    state: TuiSessionState
    stream: TranscriptStreamController
    slash_menu: SlashCommandMenu
    extensions: TuiExtensions
    commands: SlashCommandRouter
    indicator: WorkingIndicator
    bang: BangShellBuffer
    initial_thread_requested: bool
    on_runtime_attached: Callable[[AgentRuntime, PySettings, PluginRegistry | None], None]
    post_hydration: Callable[[], None]
    dispatch_submitted: Callable[[Composer.Submitted, TurnChoice | None], Awaitable[None]]
    append_notice: Callable[[str], None]
    append_error: Callable[[str], None]
    refresh_status: Callable[[], None]
    exit_app: Callable[[], None]
    on_error: Callable[[BaseException], None]

    def chrome_target(self) -> chrome.ChromeTarget:
        return chrome.ChromeTarget(self.app, self.runtime, self.settings, self.state, self.stream)

    def make_turn_runner(
        self,
        *,
        drain_queue: Callable[[], object],
        handle_reload: Callable[[ReloadRequest], None],
    ) -> TurnRunner:
        return TurnRunner(
            DeferredStartup.require(self.runtime),
            self.state,
            self.stream,
            self.indicator,
            self.append_notice,
            self.append_error,
            self.refresh_status,
            drain_queue,
            handle_reload,
        )


class DeferredStartup:
    """Own deferred runtime boot task, pre-boot submissions, and failure handoff."""

    def __init__(self, loader: RuntimeLoader | None, host: StartupHost) -> None:
        self._loader = loader
        self._host = host
        self._task: Worker[None] | None = None
        self._ready = asyncio.Event()
        self.pending: deque[PendingSubmission[Composer.Submitted]] = deque()
        self.error: BaseException | None = None
        self.runtime_entered = False
        self.modals: TuiModalController | None = None
        self.catalogs: TuiStartupHydrator
        self.unmounting = False

    @property
    def is_ready(self) -> bool:
        return self._ready.is_set() and self.error is None and not self.unmounting

    @staticmethod
    def require[T](value: T | None) -> T:
        if value is None:
            msg = "Local runtime is still starting."
            raise RuntimeError(msg)
        return value

    async def wait(self) -> bool:
        await self._ready.wait()
        return self.is_ready

    async def mount(self) -> None:
        """Mount composer immediately for deferred boot, or hydrate eagerly if runtime exists."""
        h = self._host
        composer = h.app.query_one("#composer", Composer)
        composer.keybindings = h.settings.keybindings
        if self._loader is not None:
            h.slash_menu.set_commands(build_slash_command_specs((), (), skills_enabled=False))
            h.refresh_status()
            composer.focus()
            self._task = h.app.run_worker(self._run(self._loader), group="local-startup")
            return
        await self.require(h.runtime).__aenter__()
        self.runtime_entered = True
        await self._hydrate(focus_composer=True)
        self._ready.set()

    async def _run(self, loader: RuntimeLoader) -> None:
        h = self._host
        try:
            runtime, settings, plugins = await loader()
            self._check_running()
            await runtime.__aenter__()
            h.runtime, h.settings, h.plugins = runtime, settings, plugins
            self.runtime_entered = True
            h.on_runtime_attached(runtime, settings, plugins)
            self._check_running()
            await self._hydrate(focus_composer=False)
            self._check_running()
            self._ready.set()
            if self.pending:
                h.indicator.stop()
                while self.pending and not self.unmounting:
                    item = self.pending.popleft()
                    await h.dispatch_submitted(item.message, item.choice)
        except asyncio.CancelledError:
            raise
        except (RuntimeError, ValueError, OSError, LookupError, ImportError, sqlite3.Error) as exc:
            self.pending.clear()
            h.indicator.stop()
            self.error = exc
            self._ready.set()
            h.on_error(exc)

    def _check_running(self) -> None:
        """Do not continue if a loader or runtime suppressed cancellation on exit."""
        if self.unmounting or not self._host.app.is_running:
            raise asyncio.CancelledError

    def configure(self, settings: PySettings) -> None:
        h = self._host
        h.settings = settings
        h.extensions.configure(h.plugins, settings)

    async def _hydrate(self, *, focus_composer: bool) -> None:
        h = self._host
        runtime = self.require(h.runtime)
        self.configure(h.settings)
        composer = h.app.query_one("#composer", Composer)
        composer.set_workspace(h.settings.resolved_workspace, runtime.catalog)
        await self.catalogs.mount(
            h.settings,
            h.app.query_one("#transcript", TranscriptScroll),
            h.app.query_one("#welcome-banner", WelcomeBanner),
            initial_thread_requested=h.initial_thread_requested,
            focus_composer=focus_composer,
        )
        h.post_hydration()

    async def unmount(self, active_task: asyncio.Task[None] | None) -> None:
        h = self._host
        self.unmounting = True
        self._ready.set()
        if self._task is not None and not self._task.is_finished:
            self._task.cancel()
            with contextlib.suppress(WorkerCancelled):
                await self._task.wait()
        self.pending.clear()
        h.bang.clear_context()
        await h.bang.wait_all()
        h.state.queued_prompts.clear()
        h.indicator.stop()
        if h.plugins is not None:
            h.plugins.validate_reload = None
        if self.runtime_entered:
            await self.catalogs.invalidate()
        if active_task is not None and not active_task.done():
            if h.runtime is not None:
                h.runtime.cancel(h.state.turn_state.session_id)
            active_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await active_task
        if self.runtime_entered and h.runtime is not None:
            await h.runtime.__aexit__(None, None, None)
            self.runtime_entered = False

    def restore_pending(self) -> int:
        if not self.pending:
            return 0
        h = self._host
        composer = h.app.query_one("#composer", Composer)
        items = [item.message.value for item in self.pending]
        composer.images.extend(image for item in self.pending for image in item.message.images)
        self.pending.clear()
        existing = composer.text
        parts = [*items, existing] if existing.strip() else items
        steering.replace_composer_text(composer, "\n\n".join(parts))
        h.indicator.stop()
        h.refresh_status()
        return len(items)

    def handle_cancel(self) -> None:
        h = self._host
        if not self.is_ready:
            restored = self.restore_pending()
            if clear_once(h.state):
                h.refresh_status()
            if restored > 0:
                noun = "prompt" if restored == 1 else "prompts"
                h.append_notice(f"Restored {restored} queued {noun} to the editor")
            else:
                h.bang.cancel()
            return
        if chrome.cancel_active_turn(
            h.chrome_target(), indicator=h.indicator, append_notice=h.append_notice
        ):
            h.refresh_status()
        else:
            h.bang.cancel()

    async def handle_submit(self, message: Composer.Submitted) -> None:
        h = self._host
        if message.display.startswith("!"):
            chrome.submit_bang_prompt(
                h.chrome_target(), h.bang, h.extensions.panels, message.value, h.append_error
            )
            return
        if not self.is_ready:
            if chrome.is_immediate_exit_command(message.display):
                h.exit_app()
                return
            choice = None if message.display.startswith("/") else take_choice(h.state)
            self.pending.append(PendingSubmission(message, choice))
            h.indicator.start("Starting")
            h.refresh_status()
            return
        await h.dispatch_submitted(message, None)

    def refresh_chrome(self) -> None:
        chrome.refresh_app_chrome(self._host.chrome_target(), pending_count=len(self.pending))

    async def preboot_shortcut(self, name: str) -> None:
        """Keep the app message pump available for input while the runtime is loading."""
        h = self._host
        if name == "cancel":
            self.handle_cancel()
        elif name == "clear_once":
            if clear_once(h.state):
                h.refresh_status()
        elif name == "model":
            state = h.state
            picker = ModelPickerModal(None, state.model, scoped_models=state.scoped_models)
            await h.app.push_screen(picker, self._model_choice)
            picker.run_worker(self._load_picker(picker))
        elif not chrome.handle_preboot_shortcut(h.chrome_target(), name):
            h.app.run_worker(self._deferred_shortcut(name))

    async def _load_picker(self, picker: ModelPickerModal) -> None:
        if await self.wait():
            if self._host.state.models_cache:
                picker.set_models(self._host.state.models_cache)
            await self.catalogs.populate_picker(picker)

    def _model_choice(self, choice: ModelSelectionResult | None) -> None:
        if choice is not None:
            self.require(self.modals).on_model_picked(choice)

    async def _deferred_shortcut(self, name: str) -> None:
        if await self.wait():
            await self.require(self.modals).dispatch_shortcut(name, on_cancel=self.handle_cancel)

    def build_modals(
        self,
        *,
        reset_session: Callable[[], None],
        on_session_selected: Callable[[str | None], None],
        start_turn: Callable[[SubmittedPrompt, str], Awaitable[None]],
        reload_extensions: Callable[[], Awaitable[PySettings]],
    ) -> None:
        h = self._host
        rt = self.require(h.runtime)
        self.catalogs = TuiStartupHydrator(
            CatalogHost(
                h.app,
                rt,
                h.state,
                h.stream,
                h.slash_menu,
                h.extensions.contributions,
                h.refresh_status,
                h.extensions.panels.refresh_views,
            )
        )
        self.modals = TuiModalController(
            ModalHost(
                h.app,
                rt,
                h.settings,
                h.state,
                h.stream,
                h.slash_menu,
                h.extensions.contributions,
                h.append_notice,
                h.append_error,
                h.refresh_status,
                reset_session,
                on_session_selected,
                start_turn,
                reload_extensions,
                lambda: h.commands.client_inventory,
                self.catalogs,
            )
        )
