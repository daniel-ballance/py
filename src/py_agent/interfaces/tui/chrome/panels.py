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
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.keys.hotkeys import picker_hint, shortcut
from py_agent.interfaces.tui.review.modal import DiffReview
from py_agent.interfaces.tui.review.patch import TRUNCATION_SENTINEL, Patch, parse_patch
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


def _has_git_diff(specs: dict[str, PanelSpec]) -> bool:
    spec = specs.get("git")
    return spec is not None and "diff" in spec.extra_commands


def _parse_review_request(name: str, command: str, argument: str) -> bool | str | None:
    if name != "git" or command != "diff":
        return None
    tokens = argument.lower().split()
    if "review" not in tokens:
        return None
    if tokens in (["review"], ["staged", "review"], ["review", "staged"]):
        return "staged" in tokens
    return "Usage: /diff [staged] [stat|full|review]"


class DiffNotice(SystemNoticeCard):
    """Expand the patch captured with this summary without another workspace read."""

    def __init__(self, view: PanelView, *, plugin: str = "", staged: bool = False) -> None:
        super().__init__("")
        self.plugin_name = plugin
        self.staged = staged
        self.snapshot = view
        self._summary = view.notice
        self._patch = view.detail
        self.set_expanded(expanded=view.expanded)

    def set_expanded(self, *, expanded: bool) -> None:
        self._expanded = expanded
        title, _, stats = self._summary.partition("\n")
        marker, action = ("▾", "collapse") if expanded else ("▸", "expand")
        review_hint = "  ·  F1 review" if self.plugin_name == "git" else ""
        toggle_hint = f"{shortcut('app.tools.expand')} toggles all{review_hint}"
        body = Content.assemble(
            styled(f"{marker} {title}", "bold #7aa2f7"),
            styled(f"  ·  Click to {action}  ·  {toggle_hint}", _STYLES["muted"]),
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
        self._last_diff: DiffNotice | None = None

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
        self._last_diff = None
        self.display = False

    def review_entries(self) -> list[tuple[str, str, Callable[[], None]]]:
        """Return F1 palette diff review actions only when the runtime exposes Git diff."""
        if not _has_git_diff(self._specs):
            return []
        entries: list[tuple[str, str, Callable[[], None]]] = []
        if self._last_diff is not None and self._last_diff.is_mounted:
            entries.append(
                (
                    "Review captured diff",
                    "Annotate lines from the latest /diff card",
                    self._open_captured_review,
                )
            )
        entries.extend(
            (
                (
                    "Review unstaged diff",
                    "Annotate unstaged working tree changes (/diff review)",
                    partial(self._schedule_live_review, staged=False),
                ),
                (
                    "Review staged diff",
                    "Annotate staged index changes (/diff staged review)",
                    partial(self._schedule_live_review, staged=True),
                ),
            )
        )
        return entries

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

    def _can_append_review(self) -> str | None:
        composer = self.app.query_one("#composer", Composer)
        if composer.text.lstrip().startswith(("!", "/")):
            return "Clear or submit the current ! or / draft before inserting review notes."
        return None

    def _on_review_dismiss(self, block: str | None) -> None:
        if block is not None and len(block) > 0:
            self.app.query_one("#composer", Composer).append_review(block)

    def _push_review(self, patch: Patch, *, staged: bool) -> None:
        modal = DiffReview(
            patch,
            refresh_patch=partial(self._refresh_for_review, staged=staged),
            can_append=self._can_append_review,
        )
        self.app.push_screen(modal, self._on_review_dismiss)

    async def _fetch_diff(self, *, staged: bool) -> PanelView:
        runtime, specs, thread = self._runtime, self._specs, self._thread()
        if not _has_git_diff(specs) or runtime is None:
            msg = "Git diff review is unavailable."
            raise RuntimeError(msg)
        catalog = runtime.catalog
        if not thread or not isinstance(catalog, SessionPanels):
            msg = "Session actions unavailable."
            raise RuntimeError(msg)
        args = "diff staged full" if staged else "diff full"
        view = await catalog.session_panel("git", thread, args)
        if thread != self._thread() or self._runtime is not runtime or self._specs is not specs:
            msg = "Diff request became stale."
            raise RuntimeError(msg)
        return view

    async def _refresh_for_review(self, *, staged: bool) -> Patch:
        view = await self._fetch_diff(staged=staged)
        if view.detail_format != "diff":
            msg = view.notice or "Unable to read the Git diff."
            raise ValueError(msg)
        return parse_patch(view.detail, staged=staged, notice=view.notice)

    async def _open_live_review(self, *, staged: bool) -> str | None:
        try:
            view = await self._fetch_diff(staged=staged)
        except (OSError, RuntimeError, ValueError, LookupError) as exc:
            return str(exc)
        if view.detail_format != "diff":
            return view.notice or "Unable to read the Git diff."
        if not view.detail and not view.notice.endswith(TRUNCATION_SENTINEL):
            return view.notice or "No diff to review."
        self._push_review(
            parse_patch(view.detail, staged=staged, notice=view.notice), staged=staged
        )
        return None

    def _open_captured_review(self) -> None:
        card = self._last_diff
        if not _has_git_diff(self._specs) or card is None or not card.is_mounted:
            return
        patch = parse_patch(card.snapshot.detail, staged=card.staged, notice=card.snapshot.notice)
        self._push_review(patch, staged=card.staged)

    def _schedule_live_review(self, *, staged: bool) -> None:
        async def _run() -> None:
            if (notice := await self._open_live_review(staged=staged)) is not None:
                self.app.notify(notice)

        self.app.call_later(_run)

    async def _apply_view(
        self, name: str, command: str, argument: str, view: PanelView
    ) -> str | None:
        self._views[name] = view.model_copy(update={"detail": "", "notice": ""})
        if view.refresh and name not in self._scheduled:
            self._scheduled.add(name)
            self.set_timer(0.75, partial(self._poll, name))
        self.display = any(v.text for v in self._views.values())
        self._render_views()
        self._refresh_status()
        if command and view.detail:
            if view.detail_format == "diff":
                staged = "staged" in argument.lower().split()
                card = DiffNotice(view, plugin=name, staged=staged)
                await self.app.query_one("#transcript", VerticalScroll).mount(card)
                if name == "git":
                    self._last_diff = card
            else:
                self.app.push_screen(PanelDetail(command, view.detail))
            return None
        return view.notice or None

    async def _invoke(self, name: str, argument: str, *, command: str = "") -> str | None:
        if (review_req := _parse_review_request(name, command, argument)) is not None:
            return (
                review_req
                if isinstance(review_req, str)
                else await self._open_live_review(staged=review_req)
            )
        specs, runtime, thread = self._specs, self._runtime, self._thread()
        if (spec := specs.get(name)) is None or runtime is None:
            return None
        catalog = runtime.catalog
        if not thread or not isinstance(catalog, SessionPanels):
            return "Session actions unavailable."
        try:
            view = await catalog.session_panel(
                name, thread, spec.command_arguments(command, argument)
            )
        except (OSError, RuntimeError, ValueError, LookupError) as exc:
            return str(exc)
        if thread != self._thread() or self._specs is not specs:
            return None
        return await self._apply_view(name, command, argument, view)
