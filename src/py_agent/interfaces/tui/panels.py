"""Session-bound plugin views shared by local and remote runtimes."""

from collections.abc import Callable
from functools import partial

from textual.content import Content
from textual.widgets import Static

from py_agent.interfaces.tui.indicators import styled
from py_agent.plugins import SlashCommand, TuiExtension
from py_agent.protocol import AgentRuntime, PanelSpec, PanelView, SessionPanels

_STYLES = {
    "heading": "bold #7aa2f7",
    "active": "bold #e0af68",
    "done": "#9ece6a",
    "cancelled": "strike #787c99",
    "muted": "#787c99",
}


def panel_lines(view: PanelView, width: int) -> list[Content]:
    """Style only known roles and trim by terminal cells, preserving plain task text."""
    rows = []
    for i, line in enumerate(view.text.splitlines()):
        role = view.row_styles[i] if i < len(view.row_styles) else "normal"
        style = _STYLES.get(role)
        row = styled(line, style) if style is not None else Content(line)
        rows.append(row.truncate(width, ellipsis=True) if view.row_styles else row)
    return rows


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

    def on_resize(self) -> None:
        if self.display:
            self._render_views()

    def _render_views(self) -> None:
        width = max(1, self.content_size.width or self.app.size.width - 4)
        rows = [line for view in self._views.values() for line in panel_lines(view, width)]
        maximum = self.styles.max_height
        if maximum is not None:
            height = int(maximum.resolve(self.app.size, self.app.size))
            if 1 < height < len(rows):
                commands = " · ".join(
                    f"/{self._specs[key].command}" for key, view in self._views.items() if view.text
                )
                hint = styled(f"  … {commands}", _STYLES["muted"])
                rows[height - 1] = hint.truncate(width, ellipsis=True)
        self.update(Content("\n").join(rows))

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
        self.display = any(v.text for v in self._views.values())
        self._render_views()
        self._refresh_status()
        return view.notice
