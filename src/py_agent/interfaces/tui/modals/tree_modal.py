"""Interactive Textual ModalScreen displaying Py's branching session tree."""

from collections import Counter
from typing import ClassVar

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.content import Content
from textual.markup import escape as escape_markup
from textual.screen import ModalScreen
from textual.widgets import Input, Static, Tree
from textual.widgets.tree import TreeNode

from py_agent.interfaces.tui.keys.hotkeys import picker_hint, shortcut
from py_agent.interfaces.tui.modals.session_modal import (
    RenameCallback,
    format_local_time,
    session_title,
)
from py_agent.protocol import SessionSummary

_MIN_PAIR_WIDTH = 20
_FILTERS = ("default", "userOnly", "labeledOnly")


def _segment(node: TreeNode[str], *, down: bool) -> TreeNode[str]:
    if down:
        while node.is_expanded and node.children:
            fork = len(node.children) > 1
            node = node.children[0]
            if fork:
                break
    else:
        while node.parent and node.parent.data is not None:
            node = node.parent
            if node.parent and len(node.parent.children) > 1:
                break
    return node


def _visible(session: SessionSummary, mode: str) -> bool:
    if mode == "userOnly":
        return bool(session.preview or session.latest_prompt)
    if mode == "labeledOnly":
        return bool((session.label or "").strip())
    return True


def format_session_node_label(
    session: SessionSummary, *, active_thread_id: str, width: int, repeated: bool
) -> str:
    """Keep the distinguishing key and run count visible when titles collide."""
    marker = "* " if session.thread_id == active_thread_id else ""
    run_word = "run" if session.run_count == 1 else "runs"
    key = f"  {session.thread_id[-5:]}" if repeated else ""
    suffix = f"{key}  {session.run_count} {run_word}"
    title = session_title(session)
    space = max(6, width - len(marker) - len(suffix))
    latest = session.latest_prompt
    tail = ""
    if latest is not None and latest != title and space >= _MIN_PAIR_WIDTH:
        budget = min(space // 2, max(9, space - 23))
        tail = Content(f" · {latest}").truncate(budget, ellipsis=True).plain
        space -= Content(tail).cell_length
    return marker + Content(title).truncate(space, ellipsis=True).plain + tail + suffix


class SessionTreeModal(ModalScreen[str | None]):
    """Modal browser for navigating and switching between forked session branches."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "dismiss_modal", "Close"),
    ]

    def __init__(
        self,
        sessions: list[SessionSummary],
        active_thread_id: str,
        on_rename: RenameCallback | None = None,
    ) -> None:
        super().__init__()
        self._sessions = sessions
        self._rename = on_rename
        self._mode = "default"
        self._timestamps = False
        self._editing: str | None = None
        self._active_thread_id = active_thread_id
        self._branches: list[tuple[TreeNode[str], SessionSummary, int]] = []

    def compose(self) -> ComposeResult:
        """Render the centered session tree modal."""
        with Vertical(id="tree-dialog"):
            yield Static(
                picker_hint("Session Tree · Enter switch · Esc close"),
                classes="tree-title",
                markup=False,
            )
            yield Static(id="tree-filter", markup=False)
            editor = Input(placeholder=picker_hint("Name · Enter save · Esc cancel"))
            editor.display = False
            yield editor
            yield Tree("Sessions", id="session-tree")

    @property
    def editing(self) -> bool:
        return self._editing is not None

    def tree_action(self, action: str) -> None:
        """Handle a configured shortcut while browsing, never while entering a name."""
        tree = self.query_one(Tree)
        node = tree.cursor_node
        if action.startswith("app.tree.filter."):
            self._filter(action.rsplit(".", maxsplit=1)[-1])
        elif action == "app.tree.toggleLabelTimestamp":
            self._timestamps = not self._timestamps
            self._fit_labels()
        elif node and node.data is not None:
            if action == "app.tree.editLabel":
                self._editing = node.data
                editor = self.query_one(Input)
                editor.value = next(
                    s.label or "" for s in self._sessions if s.thread_id == node.data
                )
                editor.display = True
                editor.focus()
            else:
                down = action == "app.tree.unfoldOrDown"
                start = node.parent is not None and (
                    node.parent is tree.root or len(node.parent.children) > 1
                )
                if node.children and node.is_expanded != down and (down or start):
                    node.toggle()
                else:
                    tree.move_cursor(_segment(node, down=down))

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        if self._rename and self._editing is not None and event.value.strip():
            updated = await self._rename(self._editing, event.value.strip())
            self._sessions = [
                updated if s.thread_id == updated.thread_id else s for s in self._sessions
            ]
            self.action_dismiss_modal()
            self._populate(updated.thread_id)

    def _filter(self, mode: str) -> None:
        node = self.query_one(Tree).cursor_node
        if mode.startswith("cycle"):
            step = 1 if mode == "cycleForward" else -1
            mode = self._cycle(step)
        self._mode = "default" if mode == self._mode else mode
        self._populate(node.data if node else None)

    def _cycle(self, step: int) -> str:
        """Keep the first mode for each distinct set of visible sessions."""
        views: dict[tuple[str, ...], str] = {}
        current = self._mode if self._mode in _FILTERS else "default"
        for mode in _FILTERS:
            rows = tuple(s.thread_id for s in self._sessions if _visible(s, mode))
            representative = views.setdefault(rows, mode)
            if mode == current:
                current = representative
        modes = list(views.values())
        return modes[(modes.index(current) + step) % len(modes)]

    def on_mount(self) -> None:
        """Populate the hierarchical tree from SessionSummary parent links."""
        self._populate(self._active_thread_id)

    def _populate(self, selected: str | None) -> None:
        tree = self.query_one(Tree)
        tree.move_cursor(tree.root)
        tree.clear()
        tree.root.expand()
        self._branches.clear()
        self._prefixes = Counter(session_title(s)[:18].casefold() for s in self._sessions)
        note = " · same as default in Py" if self._mode in {"noTools", "all"} else ""
        self.query_one("#tree-filter", Static).update(
            f"Filter: {self._mode}{note} · {shortcut('app.tree.filter.cycleForward')} next "
            f"{shortcut('app.tree.filter.cycleBackward')} prev · "
            f"{shortcut('app.tree.editLabel')} rename"
        )
        by_id = {item.thread_id: item for item in self._sessions}
        children_map: dict[str | None, list[SessionSummary]] = {}
        for item in self._sessions:
            if not _visible(item, self._mode):
                continue
            parent = by_id.get(item.parent_thread_id or "")
            while parent and not _visible(parent, self._mode):
                parent = by_id.get(parent.parent_thread_id or "")
            parent_key = parent.thread_id if parent else None
            children_map.setdefault(parent_key, []).append(item)

        active_node = self._attach_children(tree.root, None, children_map)
        target = next((n for n, _, _ in self._branches if n.data == selected), active_node)
        line = next((i for i, (node, _, _) in enumerate(self._branches, 1) if node is target), 0)
        tree.move_cursor_to_line(line)
        tree.focus()
        self.call_after_refresh(self._fit_labels)

    def on_resize(self) -> None:
        self.call_after_refresh(self._fit_labels)

    def _fit_labels(self) -> None:
        tree = self.query_one("#session-tree", Tree)
        for node, session, depth in self._branches:
            stamp = ""
            if self._timestamps and session.label is not None and session.last_started_at:
                stamp = f"  {format_local_time(session.last_started_at)}"
            label = format_session_node_label(
                session,
                active_thread_id=self._active_thread_id,
                width=tree.content_size.width - depth * tree.guide_depth - 4 - len(stamp),
                repeated=self._prefixes[session_title(session)[:18].casefold()] > 1,
            )
            node.set_label(escape_markup(label + stamp))

    def _attach_children(
        self,
        parent_node: TreeNode[str],
        parent_key: str | None,
        children_map: dict[str | None, list[SessionSummary]],
        depth: int = 1,
    ) -> TreeNode[str] | None:
        active_node: TreeNode[str] | None = None
        for session in children_map.get(parent_key, []):
            children = children_map.get(session.thread_id, [])
            node = parent_node.add(
                escape_markup(""),
                data=session.thread_id,
                expand=bool(children),
                allow_expand=bool(children),
            )
            self._branches.append((node, session, depth))
            if session.thread_id == self._active_thread_id:
                active_node = node
            if children:
                nested = self._attach_children(node, session.thread_id, children_map, depth + 1)
                if nested is not None:
                    active_node = nested
        return active_node

    def on_tree_node_selected(self, event: Tree.NodeSelected[str]) -> None:
        """Dismiss the modal with the selected thread ID."""
        if event.node.data is not None:
            self.dismiss(event.node.data)

    def action_dismiss_modal(self) -> None:
        """Close the session tree modal without switching threads."""
        if self.editing:
            self._editing = None
            self.query_one(Input).display = False
            self.query_one(Tree).focus()
        else:
            self.dismiss(None)
