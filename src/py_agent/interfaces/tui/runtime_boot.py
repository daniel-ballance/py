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
from py_agent.interfaces.tui import steering
from py_agent.interfaces.tui.boot_chrome import (
    ChromeTarget,
    cancel_active_turn,
    handle_preboot_shortcut,
    is_immediate_exit_command,
    refresh_app_chrome,
    submit_bang_prompt,
)
from py_agent.interfaces.tui.commands import SlashCommandRouter
from py_agent.interfaces.tui.composer import Composer
from py_agent.interfaces.tui.extensions import TuiExtensions
from py_agent.interfaces.tui.file_index import TurnPrompt
from py_agent.interfaces.tui.indicators import WorkingIndicator
from py_agent.interfaces.tui.lifecycle import TranscriptScroll
from py_agent.interfaces.tui.selection import TuiSessionState
from py_agent.interfaces.tui.shell_exec import BangShellBuffer
from py_agent.interfaces.tui.slash_menu import SlashCommandMenu, build_slash_command_specs
from py_agent.interfaces.tui.startup import StartupHost as CatalogHost
from py_agent.interfaces.tui.startup import TuiStartupHydrator
from py_agent.interfaces.tui.stream import TranscriptStreamController
from py_agent.interfaces.tui.widgets import WelcomeBanner
from py_agent.plugins import PluginRegistry
from py_agent.protocol import AgentRuntime
lazy from py_agent.interfaces.tui.modals_controller import ModalHost, TuiModalController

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
    dispatch_submitted: Callable[[Composer.Submitted], Awaitable[None]]
    append_notice: Callable[[str], None]
    append_error: Callable[[str], None]
    refresh_status: Callable[[], None]
    exit_app: Callable[[], None]
    on_error: Callable[[BaseException], None]


class DeferredStartup:
    """Own deferred runtime boot task, pre-boot submissions, and failure handoff."""

    def __init__(self, loader: RuntimeLoader | None, host: StartupHost) -> None:
        self._loader = loader
        self._host = host
        self._task: Worker[None] | None = None
        self._ready = asyncio.Event()
        self.pending: deque[Composer.Submitted] = deque()
        self.error: BaseException | None = None
        self.runtime_entered = False
        self.catalogs: TuiStartupHydrator
        self.unmounting = False

    @property
    def is_ready(self) -> bool:
        return self._ready.is_set()

    @staticmethod
    def require[T](value: T | None) -> T:
        if value is None:
            msg = "Local runtime is still starting."
            raise RuntimeError(msg)
        return value

    async def wait(self) -> bool:
        await self._ready.wait()
        return self.error is None and not self.unmounting

    async def mount(self) -> None:
        """Mount composer immediately for deferred boot, or hydrate eagerly if runtime exists."""
        h = self._host
        h.app.query_one("#transcript", TranscriptScroll).can_focus = False
        composer = h.app.query_one("#composer", Composer)
        composer.keybindings = h.settings.keybindings
        if h.runtime is None:
            h.slash_menu.set_commands(build_slash_command_specs((), (), skills_enabled=False))
            h.refresh_status()
            composer.focus()
            h.app.call_after_refresh(self._start_task)
            return
        await h.runtime.__aenter__()
        self.runtime_entered = True
        await self._hydrate(focus_composer=True)
        self._ready.set()

    def _start_task(self) -> None:
        if self.unmounting or self._task is not None or self._loader is None:
            return
        self._task = self._host.app.run_worker(self._run(), group="local-startup")

    async def _run(self) -> None:
        loader, h = self._loader, self._host
        if loader is None:
            return
        try:
            runtime, settings, plugins = await loader()
            if self.unmounting:
                return
            await runtime.__aenter__()
            h.runtime, h.settings, h.plugins = runtime, settings, plugins
            self.runtime_entered = True
            h.on_runtime_attached(runtime, settings, plugins)
            if self.unmounting:
                return
            await self._hydrate(focus_composer=False)
            if self.unmounting:
                return
            self._ready.set()
            if self.pending:
                h.indicator.stop()
                while self.pending and not self.unmounting:
                    await h.dispatch_submitted(self.pending.popleft())
        except asyncio.CancelledError:
            raise
        except (RuntimeError, ValueError, OSError, LookupError, ImportError, sqlite3.Error) as exc:
            self.pending.clear()
            h.indicator.stop()
            self.error = exc
            self._ready.set()
            h.on_error(exc)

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

    def _chrome(self) -> ChromeTarget:
        h = self._host
        return ChromeTarget(h.app, h.runtime, h.settings, h.state, h.stream)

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
        if self.runtime_entered and h.runtime is not None:
            await h.runtime.__aexit__(None, None, None)
            self.runtime_entered = False

    def restore_pending(self) -> int:
        if not self.pending:
            return 0
        h = self._host
        items = [item.value for item in self.pending]
        self.pending.clear()
        composer = h.app.query_one("#composer", Composer)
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
            if restored > 0:
                noun = "prompt" if restored == 1 else "prompts"
                h.append_notice(f"Restored {restored} queued {noun} to the editor")
            else:
                h.bang.cancel()
            return
        if cancel_active_turn(self._chrome(), indicator=h.indicator, append_notice=h.append_notice):
            h.refresh_status()
        else:
            h.bang.cancel()

    async def handle_submit(self, message: Composer.Submitted) -> None:
        h = self._host
        if message.value.startswith("!"):
            submit_bang_prompt(
                self._chrome(), h.bang, h.extensions.panels, message.value, h.append_error
            )
            return
        if not self.is_ready:
            if is_immediate_exit_command(message.value):
                h.exit_app()
                return
            self.pending.append(message)
            h.indicator.start("Starting")
            h.refresh_status()
            return
        await h.dispatch_submitted(message)

    def refresh_chrome(self) -> None:
        refresh_app_chrome(self._chrome(), pending_count=len(self.pending))

    def handle_preboot_shortcut(self, name: str) -> bool:
        if name == "cancel":
            self.handle_cancel()
            return True
        return handle_preboot_shortcut(self._chrome(), name)

    def build_modals(
        self,
        *,
        reset_session: Callable[[], None],
        on_session_selected: Callable[[str | None], None],
        start_turn: Callable[[TurnPrompt, str], Awaitable[None]],
        reload_extensions: Callable[[], PySettings],
    ) -> TuiModalController:
        h = self._host
        self.catalogs = TuiStartupHydrator(
            CatalogHost(
                h.app,
                self.require(h.runtime),
                h.state,
                h.stream,
                h.slash_menu,
                h.extensions.contributions,
                h.refresh_status,
                h.extensions.panels.refresh_views,
            )
        )
        return TuiModalController(
            ModalHost(
                app=h.app,
                runtime=self.require(h.runtime),
                settings=h.settings,
                state=h.state,
                stream=h.stream,
                slash_menu=h.slash_menu,
                contributions=h.extensions.contributions,
                append_notice=h.append_notice,
                append_error=h.append_error,
                refresh_status=h.refresh_status,
                reset_session=reset_session,
                on_session_selected=on_session_selected,
                start_turn=start_turn,
                reload_extensions=reload_extensions,
                client_inventory=lambda: h.commands.client_inventory,
                startup=self.catalogs,
            )
        )
