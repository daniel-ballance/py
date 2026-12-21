"""Session-bound plugin views shared by local and remote runtimes."""

from collections.abc import Callable
from functools import partial
from typing import ClassVar

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical, VerticalScroll
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Static

from py_agent.interfaces.tui.chrome.indicators import highlight_diff, styled
from py_agent.interfaces.tui.keys.hotkeys import picker_hint, shortcut
from py_agent.interfaces.tui.transcript.widgets import SystemNoticeCard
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
        if view.row_styles and width > 0 and row.cell_length > width:
            row = row.truncate(width - 1) + Content("…")
        rows.append(row)
    return rows


class DiffNotice(SystemNoticeCard):
    """Expand the patch captured with this summary without another workspace read."""

    def __init__(self, view: PanelView) -> None:
        super().__init__("")
        self._summary = view.notice
        self._patch = view.detail
        self.set_expanded(expanded=view.expanded)

    def set_expanded(self, *, expanded: bool) -> None:
        self._expanded = expanded
        title, _, stats = self._summary.partition("\n")
        marker, action = ("▾", "collapse") if expanded else ("▸", "expand")
        body = Content.assemble(
            styled(f"{marker} {title}", "bold #7aa2f7"),
            styled(
                f"  ·  Click to {action}  ·  {shortcut('app.tools.expand')} toggles all",
                _STYLES["muted"],
            ),
            Content(f"\n{stats}"),
        )
        if expanded:
            body = Content.assemble(body, Content("\n\n"), highlight_diff(self._patch.splitlines()))
        self.update(body)

    def on_click(self) -> None:
        self.set_expanded(expanded=not self._expanded)


class PanelDetail(ModalScreen[None]):
    """Keep a plugin's drill-down separate from the conversation transcript."""

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "close", "Close")]

    def __init__(self, command: str, text: str) -> None:
        super().__init__()
        self._heading = f"{command.capitalize()}  ·  " + picker_hint("Esc to close")
        self._text = text

    def compose(self) -> ComposeResult:
        with Vertical(id="panel-dialog"):
            yield Static(self._heading, classes="modal-title", markup=False)
            with VerticalScroll():
                yield Static(self._text, markup=False, id="panel-content")

    def action_close(self) -> None:
        self.dismiss()


class PluginPanels(Static):
    """Keep plain-text panels and badges scoped to the selected thread."""

    def __init__(
        self,
        runtime: AgentRuntime | None,
        thread: Callable[[], str],
        refresh_status: Callable[[], None],
    ) -> None:
        super().__init__("", id="plugin-panels", markup=False)
        self.display = False
        self._runtime = runtime
        self._thread = thread
        self._refresh_status = refresh_status
        self._specs: dict[str, PanelSpec] = {}
        self._views: dict[str, PanelView] = {}
        self._scheduled: set[str] = set()

    def extension(self, specs: dict[str, PanelSpec]) -> TuiExtension:
        return TuiExtension(
            commands=[
                SlashCommand(command, description, partial(self._invoke, name, command=command))
                for name, spec in specs.items()
                for command, description in (
                    (spec.command, spec.description),
                    *spec.extra_commands.items(),
                )
            ]
        )

    def badges(self) -> str:
        return "  ".join(view.badge for view in self._views.values() if view.badge)

    def footer(self) -> str:
        return "  ".join(view.footer for view in self._views.values() if view.footer)

    def cost(self) -> float:
        return sum(view.cost_usd for view in self._views.values())

    def attach_runtime(self, runtime: AgentRuntime) -> None:
        """Bind the live runtime once deferred local startup finishes."""
        self._runtime = runtime

    def configure(self, specs: dict[str, PanelSpec]) -> None:
        self._specs = specs
        self.reset()

    def reset(self) -> None:
        self._views.clear()
        self.display = False

    async def refresh_views(self, kind: str = "") -> None:
        for name, spec in self._specs.items():
            if spec.events and (not kind or kind.startswith(spec.events)):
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

    async def _poll(self, name: str) -> None:
        self._scheduled.discard(name)
        view = self._views.get(name)
        if view is not None and view.refresh:
            await self._invoke(name, "")

    async def _invoke(self, name: str, argument: str, *, command: str = "") -> str | None:
        specs = self._specs
        spec = specs.get(name)
        if spec is None or self._runtime is None:
            return None
        catalog = self._runtime.catalog
        thread = self._thread()
        if not thread or not isinstance(catalog, SessionPanels):
            return "Session actions unavailable."
        try:
            args = spec.command_arguments(command, argument)
            view = await catalog.session_panel(name, thread, args)
        except (OSError, RuntimeError, ValueError, LookupError) as exc:
            return str(exc)
        if thread != self._thread() or self._specs is not specs:
            return None
        self._views[name] = view.model_copy(update={"detail": "", "notice": ""})
        if view.refresh and name not in self._scheduled:
            self._scheduled.add(name)
            self.set_timer(0.75, partial(self._poll, name))
        self.display = any(v.text for v in self._views.values())
        self._render_views()
        self._refresh_status()
        if command and view.detail:
            if view.detail_format == "diff":
                await self.app.query_one("#transcript", VerticalScroll).mount(DiffNotice(view))
            else:
                self.app.push_screen(PanelDetail(command, view.detail))
            return None
        return view.notice or None
