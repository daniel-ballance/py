"""Interactive Textual ModalScreen displaying Py's branching session tree."""

from collections import Counter
from typing import ClassVar

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.content import Content
from textual.markup import escape as escape_markup
from textual.screen import ModalScreen
from textual.widgets import Static, Tree
from textual.widgets.tree import TreeNode

from py_agent.interfaces.tui.hotkeys import picker_hint
from py_agent.interfaces.tui.session_modal import session_title
from py_agent.protocol import SessionSummary

_MIN_PAIR_WIDTH = 20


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
    ) -> None:
        super().__init__()
        self._sessions = sessions
        self._active_thread_id = active_thread_id
        self._branches: list[tuple[TreeNode[str], SessionSummary, int]] = []
        self._prefixes = Counter(session_title(s)[:18].casefold() for s in sessions)

    def compose(self) -> ComposeResult:
        """Render the centered session tree modal."""
        with Vertical(id="tree-dialog"):
            yield Static(
                picker_hint("Session Tree · Enter switch · Esc close"),
                classes="tree-title",
                markup=False,
            )
            yield Tree("Sessions", id="session-tree")

    def on_mount(self) -> None:
        """Populate the hierarchical tree from SessionSummary parent links."""
        tree = self.query_one("#session-tree", Tree)
        tree.root.expand()
        by_id = {item.thread_id: item for item in self._sessions}
        children_map: dict[str | None, list[SessionSummary]] = {}
        for item in self._sessions:
            parent_key = item.parent_thread_id if item.parent_thread_id in by_id else None
            children_map.setdefault(parent_key, []).append(item)

        active_node = self._attach_children(tree.root, None, children_map)
        if active_node is not None:
            self.call_after_refresh(tree.move_cursor, active_node)
        tree.focus()
        self.call_after_refresh(self._fit_labels)

    def on_resize(self) -> None:
        self.call_after_refresh(self._fit_labels)

    def _fit_labels(self) -> None:
        tree = self.query_one("#session-tree", Tree)
        for node, session, depth in self._branches:
            label = format_session_node_label(
                session,
                active_thread_id=self._active_thread_id,
                width=tree.content_size.width - depth * tree.guide_depth - 4,
                repeated=self._prefixes[session_title(session)[:18].casefold()] > 1,
            )
            node.set_label(escape_markup(label))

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
        self.dismiss(None)
