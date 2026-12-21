"""Textual Command Palette provider surfacing Py actions, sessions, and skills."""

from collections.abc import Callable
from functools import partial
from heapq import nlargest
from operator import itemgetter
from typing import Protocol, runtime_checkable

from textual.binding import Binding, BindingType
from textual.command import DiscoveryHit, Hit, Hits, Provider
from textual.content import Content

from py_agent.interfaces.tui.chrome.panels import PluginPanels
from py_agent.interfaces.tui.modals.session_modal import session_title
from py_agent.protocol import AgentRuntime

type PaletteEntry = tuple[str, str, Callable[[], None]]


@runtime_checkable
class PaletteHost(Protocol):
    """Minimal surface required by PyCommandProvider from the hosting Textual App."""

    @property
    def runtime(self) -> AgentRuntime:
        """Return the active AG-UI runtime."""
        ...

    def run_palette_command(self, raw_command: str) -> None:
        """Schedule a slash command selected from the Command Palette."""
        ...


_BUILTIN_PALETTE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Switch model", "Open the fuzzy model picker (/model)", "/model"),
    ("Scoped models", "Choose models to cycle through (/scoped-models)", "/scoped-models"),
    ("Thinking level", "Choose reasoning effort (/thinking)", "/thinking"),
    ("Resume session picker", "Search or manage sessions (/resume)", "/resume"),
    ("Plugins", "Inspect active plugins, sources and diagnostics (/plugins)", "/plugins"),
    ("Project trust", "Manage local folder trust for future launches (/trust)", "/trust"),
    ("Reload runtime", "Hot-reload config, skills, agents, plugins, context (/reload)", "/reload"),
    ("Copy last response", "Copy the last assistant message to clipboard (/copy)", "/copy"),
    ("Export session", "Export session transcript to HTML (/export)", "/export"),
    ("Keyboard shortcuts", "Show editor and app keys (/hotkeys)", "/hotkeys"),
    ("New session", "Start a fresh session thread", "/new"),
    ("Fork session", "Fork the active session into a new child branch", "/fork"),
    ("Session tree", "Browse and switch between forked session branches", "/tree"),
    ("Manage queued follow-ups", "Inspect, edit, or remove queued follow-ups (/queue)", "/queue"),
    ("Compact session", "Clear older tool outputs in the active session", "/compact"),
    ("Clear transcript", "Clear visible transcript widgets", "/clear"),
)


def _builtin_palette_entries(host: PaletteHost) -> list[PaletteEntry]:
    return [
        (label, help_text, partial(host.run_palette_command, cmd))
        for label, help_text, cmd in _BUILTIN_PALETTE_SPECS
    ]


class PyCommandProvider(Provider):
    """Provide actions, skills, and persisted sessions to the F1 palette."""

    def _review_entries(self) -> list[PaletteEntry]:
        panels = next(iter(self.app.query(PluginPanels)), None)
        return panels.review_entries() if panels is not None else []

    async def discover(self) -> Hits:
        """Open with useful commands before the first keystroke."""
        host = self._host()
        if host is not None:
            for label, help_text, callback in self._review_entries():
                yield DiscoveryHit(label, callback, help=help_text)
            for label, help_text, cmd in _BUILTIN_PALETTE_SPECS:
                if cmd in {"/model", "/thinking", "/resume", "/new", "/tree", "/hotkeys"}:
                    yield DiscoveryHit(
                        label, partial(host.run_palette_command, cmd), help=help_text
                    )

    async def search(self, query: str) -> Hits:
        """Yield matching Command Palette hits for the current query."""
        host = self._host()
        if host is None:
            return
        matcher = self.matcher(query)
        immediate = [*self._review_entries(), *_builtin_palette_entries(host)]
        for label, help_text, callback in immediate:
            score = matcher.match(label)
            if score > 0:
                yield Hit(score, matcher.highlight(label), callback, help=help_text)
        skill_entries = [
            (
                f"Skill: {skill.name}",
                skill.description,
                partial(host.run_palette_command, f"/skill:{skill.name}"),
            )
            for skill in await host.runtime.list_skill_summaries()
            if skill.user_invocable
        ]
        for label, help_text, callback in skill_entries:
            score = matcher.match(label)
            if score > 0:
                yield Hit(score, matcher.highlight(label), callback, help=help_text)
        ranked = (
            (
                max(
                    matcher.match(f"Resume session: {session_title(session)}"),
                    matcher.match(session.thread_id),
                    matcher.match(session.preview or ""),
                    matcher.match(session.latest_prompt or ""),
                ),
                session,
            )
            for session in await host.runtime.list_sessions()
        )
        for score, session in nlargest(10, ranked, key=itemgetter(0)):
            label = f"Resume session: {session_title(session)}"
            help_text = f"{session.thread_id} · {session.run_count} " + (
                "run" if session.run_count == 1 else "runs"
            )
            callback = partial(host.run_palette_command, f"/resume {session.thread_id}")
            if score > 0:
                width = max(20, min(82, self.screen.size.width - 12))
                shown = Content(label).truncate(width, ellipsis=True).plain
                yield Hit(score, matcher.highlight(shown), callback, help=help_text)

    def _host(self) -> PaletteHost | None:
        app = self.app
        if isinstance(app, PaletteHost):
            return app
        return None


PY_APP_BINDINGS: list[BindingType] = [
    Binding("ctrl+c", "ctrl_c", "Quit (2x)"),
    Binding("escape", "shortcut('cancel')", "Cancel"),
    Binding("shift+tab", "shortcut('reasoning')", "Cycle Reasoning", priority=True),
    Binding("ctrl+l", "shortcut('model')", "Models", priority=True),
    Binding("alt+x", "shortcut('clear_once')", "Clear Once", priority=True),
    Binding("ctrl+p", "shortcut('cycle_model_next')", "Next Model", priority=True),
    Binding("alt+p", "shortcut('cycle_model_prev')", "Prev Model", priority=True),
    Binding("ctrl+o", "shortcut('toggle_tools')", "Toggle Tools", priority=True),
    Binding("ctrl+t", "shortcut('toggle_thinking')", "Toggle Thinking", priority=True),
    Binding("ctrl+n", "shortcut('new_session')", "New Session"),
    Binding("pageup", "shortcut('page_up')", "Scroll Up"),
    Binding("pagedown", "shortcut('page_down')", "Scroll Down"),
    Binding("ctrl+home", "shortcut('scroll_home')", "Top"),
    Binding("ctrl+end", "shortcut('scroll_end')", "Bottom"),
]
