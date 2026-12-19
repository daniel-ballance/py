"""Textual Command Palette provider surfacing Py actions, sessions, and skills."""

from collections.abc import Callable
from functools import partial
from typing import Protocol, runtime_checkable

from textual.command import Hit, Hits, Provider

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
    ("Switch model", "Open the fuzzy model picker (/model, Ctrl+L)", "/model"),
    ("Scoped models", "Configure models for Ctrl+P cycling (/scoped-models)", "/scoped-models"),
    ("Thinking level", "Choose reasoning effort for active model (/thinking)", "/thinking"),
    ("Resume session picker", "Search, rename, delete, or resume a session (/resume)", "/resume"),
    ("Reload runtime", "Hot-reload config, skills, agents, plugins, context (/reload)", "/reload"),
    ("Copy last response", "Copy the last assistant message to clipboard (/copy)", "/copy"),
    ("Export session", "Export session transcript to HTML (/export)", "/export"),
    ("Keyboard shortcuts", "Show active TUI and editor hotkeys (/hotkeys)", "/hotkeys"),
    ("New session", "Start a fresh session thread", "/new"),
    ("Fork session", "Fork the active session into a new child branch", "/fork"),
    ("Session tree", "Browse and switch between forked session branches", "/tree"),
    ("Compact session", "Clear older tool outputs in the active session", "/compact"),
    ("Clear transcript", "Clear visible transcript widgets", "/clear"),
)


def _builtin_palette_entries(host: PaletteHost) -> list[PaletteEntry]:
    return [
        (label, help_text, partial(host.run_palette_command, cmd))
        for label, help_text, cmd in _BUILTIN_PALETTE_SPECS
    ]


class PyCommandProvider(Provider):
    """Provides built-in commands, discovered skills, and persisted sessions to Ctrl+P."""

    async def search(self, query: str) -> Hits:
        """Yield matching Command Palette hits for the current query."""
        host = self._host()
        if host is None:
            return
        matcher = self.matcher(query)
        entries = _builtin_palette_entries(host)
        entries.extend(
            (
                f"Skill: {skill.name}",
                skill.description,
                partial(host.run_palette_command, f"/skill:{skill.name}"),
            )
            for skill in await host.runtime.list_skill_summaries()
            if skill.user_invocable
        )
        entries.extend(
            (
                f"Resume session: {session.thread_id}",
                f"{session.run_count} persisted run(s)",
                partial(host.run_palette_command, f"/resume {session.thread_id}"),
            )
            for session in (await host.runtime.list_sessions())[:10]
        )
        for label, help_text, callback in entries:
            score = matcher.match(label)
            if score > 0:
                yield Hit(score, matcher.highlight(label), callback, help=help_text)

    def _host(self) -> PaletteHost | None:
        app = self.app
        if isinstance(app, PaletteHost):
            return app
        return None
