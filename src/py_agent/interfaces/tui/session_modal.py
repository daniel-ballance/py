"""Interactive Textual modal for searching, sorting, renaming, deleting, and resuming sessions."""

from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timedelta
from typing import ClassVar

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.content import Content
from textual.events import Resize
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from py_agent.interfaces.tui.hotkeys import picker_hint, shortcut
from py_agent.interfaces.tui.session_filter import _matches_session, _sort_sessions, session_title
from py_agent.protocol import AgentRuntime, ConcurrentRunError, SessionSummary

_SHORT_TIME_WIDTH, _TWO_PROMPT_WIDTH = 56, 30
_SORT_MODES: tuple[str, ...] = ("recent", "runs", "name")
_SEARCH_PLACEHOLDER = "Search prompts, names or IDs"
_RENAME_PLACEHOLDER = "New session name (Enter to save, Esc to cancel)..."

type RenameCallback = Callable[[str, str], Awaitable[SessionSummary]]
type DeleteCallback = Callable[[str], Awaitable[bool]]


def format_local_time(moment: datetime, *, now: datetime | None = None) -> str:
    """Show stored UTC times on the user's clock, naming today and yesterday like Pi."""
    local = moment.astimezone() if moment.tzinfo is not None else moment
    today = (now or datetime.now(tz=local.tzinfo)).date()
    clock = local.strftime("%H:%M")
    if local.date() == today:
        return f"today {clock}"
    if local.date() == today - timedelta(days=1):
        return f"yesterday {clock}"
    return local.strftime("%Y-%m-%d %H:%M")


def _format_session_row(
    session: SessionSummary, active_thread_id: str, width: int, *, repeated: bool = False
) -> Content:
    marker = "* " if session.thread_id == active_thread_id else "  "
    run_word = "run" if session.run_count == 1 else "runs"
    details = f"  {session.run_count} {run_word}"
    if session.last_started_at is not None:
        details += f"  {format_local_time(session.last_started_at)}"
    if repeated:
        details = f"  {session.thread_id[-5:]}" + details
    if width < _SHORT_TIME_WIDTH and session.last_started_at:
        stamp = format_local_time(session.last_started_at)
        short = (
            stamp[-5:]
            if stamp.startswith("today ")
            else session.last_started_at.astimezone().strftime("%b %d")
        )
        details = details.replace(stamp, short)
    title = session_title(session)
    prefix = "fork · " if session.parent_thread_id is not None else ""
    space = max(8, width - len(details))
    latest = session.latest_prompt
    show_latest = bool(latest and latest != title and space >= _TWO_PROMPT_WIDTH)
    tail = space // 2 if show_latest else 0
    name = Content(marker + prefix + title).truncate(space - tail, ellipsis=True, pad=True)
    if show_latest:
        name += Content(f" · {latest}").truncate(tail, ellipsis=True, pad=True).stylize("dim")
    return Content.assemble(name, Content(details).stylize("dim"))


def session_picker(
    sessions: Sequence[SessionSummary], active: str, runtime: AgentRuntime
) -> SessionPickerModal:
    """Use the catalog workspace, not a remote client's local directory."""
    return SessionPickerModal(
        sessions,
        active,
        workspace=runtime.session_info(active).workspace,
        on_rename=runtime.catalog.rename_session,
        on_delete=runtime.catalog.delete_session,
    )


class SessionPickerModal(ModalScreen[str | None]):
    """Interactive session browser with search, sort, named filter, inline rename, and delete."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "dismiss_modal", "Close", priority=True),
        Binding("ctrl+r", "start_rename", "Rename", priority=True),
        Binding("ctrl+p", "toggle_path", "Paths", priority=True),
        Binding("ctrl+backspace", "delete_if_empty", "Delete if empty", priority=True),
        Binding("ctrl+d", "delete_session", "Delete", priority=True),
        Binding("ctrl+s", "cycle_sort", "Sort", priority=True),
        Binding("ctrl+n", "toggle_named", "Named Only", priority=True),
        Binding("up", "navigate('up')", "Up", show=False, priority=True),
        Binding("down", "navigate('down')", "Down", show=False, priority=True),
        Binding("pageup", "navigate('page_up')", "PgUp", show=False, priority=True),
        Binding("pagedown", "navigate('page_down')", "PgDn", show=False, priority=True),
    ]

    def __init__(
        self,
        sessions: Sequence[SessionSummary],
        active_thread_id: str,
        *,
        workspace: str = "",
        on_rename: RenameCallback | None = None,
        on_delete: DeleteCallback | None = None,
    ) -> None:
        super().__init__()
        self._workspace = workspace
        self._show_path = False
        self._sessions = list(sessions)
        self._active_thread_id = active_thread_id
        self._on_rename = on_rename
        self._on_delete = on_delete
        self._sort_idx = 0
        self._named_only = False
        self._renaming_thread_id: str | None = None
        self._saved_query = ""
        self._visible: list[SessionSummary] = []

    def compose(self) -> ComposeResult:
        """Render the centered interactive session picker modal."""
        with Vertical(id="session-dialog"):
            yield Static(
                self._title_text(), id="session-title", classes="modal-title", markup=False
            )
            yield Input(placeholder=_SEARCH_PLACEHOLDER, id="session-search")
            yield Static("", id="session-status", classes="modal-status", markup=False)
            yield OptionList(id="session-list")
            yield Static(
                picker_hint(
                    "Enter resume · Ctrl+R rename · Ctrl+D delete · Ctrl+S sort"
                    " · Ctrl+N named · Esc close",
                    "session",
                )
                + f" · {shortcut('app.session.togglePath')} path"
                + f" · {shortcut('app.session.deleteNoninvasive')} delete if search empty",
                classes="modal-hint",
                markup=False,
            )

    def on_mount(self) -> None:
        """Populate visible sessions and focus the search input."""
        self._refresh_list("", highlight_id=self._active_thread_id)
        self.query_one("#session-search", Input).focus()

    def on_resize(self, _event: Resize) -> None:
        self._refresh_highlight()

    def _refresh_highlight(self) -> None:
        current = self._highlighted_session()
        if current is not None:
            query = (
                self._saved_query
                if self._renaming_thread_id is not None
                else self.query_one(Input).value
            )
            self._refresh_list(query, highlight_id=current.thread_id)

    def _title_text(self) -> str:
        mode = _SORT_MODES[self._sort_idx]
        suffix = " · named only" if self._named_only else ""
        return f"Sessions · sort: {mode}{suffix}"

    def _set_status(self, text: str) -> None:
        self.query_one("#session-status", Static).update(text)

    def _highlighted_session(self) -> SessionSummary | None:
        idx = self.query_one("#session-list", OptionList).highlighted
        if idx is None or not (0 <= idx < len(self._visible)):
            return None
        return self._visible[idx]

    def _refresh_list(self, query: str, *, highlight_id: str | None = None) -> None:
        mode = _SORT_MODES[self._sort_idx]
        filtered = [
            s for s in self._sessions if _matches_session(s, query, named_only=self._named_only)
        ]
        self._visible = _sort_sessions(filtered, mode)
        opt_list = self.query_one("#session-list", OptionList)
        opt_list.clear_options()
        highlight_idx = 0
        prefixes = Counter(session_title(s)[:18].casefold() for s in self._visible)
        for idx, session in enumerate(self._visible):
            label = _format_session_row(
                session,
                self._active_thread_id,
                opt_list.content_size.width - 4,
                repeated=prefixes[session_title(session)[:18].casefold()] > 1,
            )
            if self._show_path and self._workspace:
                label += Content(f"\n  {self._workspace}").stylize("dim")
            opt_list.add_option(Option(label, id=session.thread_id))
            if highlight_id is not None and session.thread_id == highlight_id:
                highlight_idx = idx
        if self._visible:
            opt_list.highlighted = highlight_idx
        if self._renaming_thread_id is None:
            self._set_status("" if self._visible else "No matching sessions.")

    def _exit_rename_mode(self, *, highlight_id: str | None = None) -> None:
        self._renaming_thread_id = None
        search = self.query_one("#session-search", Input)
        search.placeholder = _SEARCH_PLACEHOLDER
        with search.prevent(Input.Changed):
            search.value = self._saved_query
        self._refresh_list(self._saved_query, highlight_id=highlight_id)
        search.focus()

    @on(Input.Changed)
    def _filter_search(self, event: Input.Changed) -> None:
        """Filter sessions live while not in inline rename mode."""
        if self._renaming_thread_id is None:
            self._refresh_list(event.value)

    @on(Input.Submitted)
    async def _submit_search(self, event: Input.Submitted) -> None:
        """Commit an inline rename or resume the highlighted session on Enter."""
        if self._renaming_thread_id is not None:
            thread_id = self._renaming_thread_id
            if self._on_rename is not None:
                if not event.value.strip():
                    self._set_status("Enter a name or press " + picker_hint("Esc to cancel."))
                    return
                updated = await self._on_rename(thread_id, event.value.strip())
                self._sessions = [
                    updated if s.thread_id == thread_id else s for s in self._sessions
                ]
            self._exit_rename_mode(highlight_id=thread_id)
            self._set_status(f"Renamed {thread_id}.")
            return
        if (session := self._highlighted_session()) is not None:
            self.dismiss(session.thread_id)

    @on(OptionList.OptionSelected)
    def _select_session(self, _event: OptionList.OptionSelected) -> None:
        """Resume the selected session when not in inline rename mode."""
        if self._renaming_thread_id is not None:
            return
        if (session := self._highlighted_session()) is not None:
            self.dismiss(session.thread_id)

    async def action_delete_if_empty(self) -> None:
        """Keep word editing available in searches and inline names."""
        search = self.query_one(Input)
        if search.value or self._renaming_thread_id is not None:
            search.action_delete_left_word()
        else:
            await self.action_delete_session()

    def check_consume_key(self, key: str, character: str | None) -> bool:
        _ = character
        return key == "ctrl+p"

    def action_toggle_path(self) -> None:
        """All summaries in this catalog share the runtime workspace."""
        self._show_path = not self._show_path
        self._refresh_highlight()

    def action_cycle_sort(self) -> None:
        """Cycle session sort order between recent, runs, and name."""
        if self._renaming_thread_id is not None:
            return
        self._sort_idx = (self._sort_idx + 1) % len(_SORT_MODES)
        self.query_one("#session-title", Static).update(self._title_text())
        cur = self._highlighted_session()
        self._refresh_list(
            self.query_one("#session-search", Input).value,
            highlight_id=cur.thread_id if cur is not None else None,
        )

    def action_toggle_named(self) -> None:
        """Toggle filtering to sessions that have an explicit display name."""
        if self._renaming_thread_id is not None:
            return
        self._named_only = not self._named_only
        self.query_one("#session-title", Static).update(self._title_text())
        self._refresh_list(self.query_one("#session-search", Input).value)

    def action_start_rename(self) -> None:
        """Enter inline rename mode for the highlighted session."""
        if self._renaming_thread_id is not None:
            return
        session = self._highlighted_session()
        if session is None:
            return
        if self._on_rename is None:
            self._set_status("Rename is unavailable.")
            return
        search = self.query_one("#session-search", Input)
        self._saved_query = search.value
        self._renaming_thread_id = session.thread_id
        search.placeholder = picker_hint(_RENAME_PLACEHOLDER)
        with search.prevent(Input.Changed):
            search.value = session.label or ""
        self._set_status(
            f"Renaming {session.thread_id} - " + picker_hint("Enter save · Esc cancel")
        )
        search.focus()

    async def action_delete_session(self) -> None:
        """Delete the highlighted session unless it is currently active."""
        if self._renaming_thread_id is not None:
            return
        session = self._highlighted_session()
        if session is None:
            return
        if session.thread_id == self._active_thread_id:
            self._set_status("Cannot delete the active session.")
            return
        if self._on_delete is None:
            self._set_status("Delete is unavailable.")
            return
        try:
            deleted = await self._on_delete(session.thread_id)
        except ConcurrentRunError:
            self._set_status("That session is busy. Try again when its turn finishes.")
            return
        if deleted:
            self._sessions = [s for s in self._sessions if s.thread_id != session.thread_id]
            self._refresh_list(self.query_one("#session-search", Input).value)
            self._set_status(f"Deleted {session.thread_id}.")

    def action_navigate(self, direction: str) -> None:
        """Forward navigation keys to the session list when not renaming."""
        if self._renaming_thread_id is not None:
            return
        opt_list = self.query_one("#session-list", OptionList)
        nav = {
            "up": opt_list.action_cursor_up,
            "down": opt_list.action_cursor_down,
            "page_up": opt_list.action_page_up,
            "page_down": opt_list.action_page_down,
        }
        if opt_list.option_count > 0 and (fn := nav.get(direction)) is not None:
            fn()

    def action_dismiss_modal(self) -> None:
        """Cancel inline rename mode if active, otherwise close the modal."""
        if self._renaming_thread_id is not None:
            thread_id = self._renaming_thread_id
            self._set_status("")
            self._exit_rename_mode(highlight_id=thread_id)
            return
        self.dismiss(None)
