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


def _builtin_palette_entries(host: PaletteHost) -> list[PaletteEntry]:
    return [
        ("New session", "Start a fresh session thread", partial(host.run_palette_command, "/new")),
        (
            "Fork session",
            "Fork the active session into a new child branch",
            partial(host.run_palette_command, "/fork"),
        ),
        (
            "Session tree",
            "Browse and switch between forked session branches",
            partial(host.run_palette_command, "/tree"),
        ),
        (
            "Compact session",
            "Clear older tool outputs in the active session",
            partial(host.run_palette_command, "/compact"),
        ),
        (
            "List sessions",
            "Show persisted sessions in the transcript",
            partial(host.run_palette_command, "/sessions"),
        ),
        (
            "List skills",
            "Show discovered skills in the transcript",
            partial(host.run_palette_command, "/skills"),
        ),
        (
            "Clear transcript",
            "Clear visible transcript widgets",
            partial(host.run_palette_command, "/clear"),
        ),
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
