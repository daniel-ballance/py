"""Session-bound plugin views shared by local and remote runtimes."""

from collections.abc import Callable
from functools import partial

from textual.widgets import Static

from py_agent.plugins import SlashCommand, TuiExtension
from py_agent.protocol import AgentRuntime, PanelSpec, PanelView, SessionPanels


class PluginPanels(Static):
    """Keep plain-text panels and badges scoped to the selected thread."""

    def __init__(
        self, runtime: AgentRuntime, thread: Callable[[], str], refresh_status: Callable[[], None]
    ) -> None:
        super().__init__("", id="plugin-panels", markup=False)
        self.display = False
        self._runtime = runtime
        self._thread = thread
        self._refresh_status = refresh_status
        self._specs: dict[str, PanelSpec] = {}
        self._views: dict[str, PanelView] = {}

    def extension(self, specs: dict[str, PanelSpec]) -> TuiExtension:
        return TuiExtension(
            commands=[
                SlashCommand(spec.command, spec.description, partial(self._invoke, name))
                for name, spec in specs.items()
            ]
        )

    def badges(self) -> str:
        return "  ".join(view.badge for view in self._views.values() if view.badge)

    def configure(self, specs: dict[str, PanelSpec]) -> None:
        self._specs = specs
        self.reset()

    def reset(self) -> None:
        self._views.clear()
        self.display = False

    async def refresh_views(self, kind: str = "") -> None:
        for name, spec in self._specs.items():
            if not kind or kind.startswith(spec.events):
                await self._invoke(name, "")

    async def _invoke(self, name: str, argument: str) -> str:
        catalog = self._runtime.catalog
        thread = self._thread()
        if not thread or not isinstance(catalog, SessionPanels):
            return "Session actions unavailable."
        try:
            view = await catalog.session_panel(name, thread, argument)
        except (OSError, RuntimeError, ValueError, LookupError) as exc:
            return str(exc)
        if thread != self._thread() or name not in self._specs:
            return ""
        self._views[name] = view
        text = "\n".join(v.text for v in self._views.values() if v.text)
        self.update(text)
        self.display = bool(text)
        self._refresh_status()
        return view.notice
