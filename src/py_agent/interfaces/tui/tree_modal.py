"""Interactive Textual ModalScreen displaying Py's branching session tree."""

from typing import ClassVar

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Static, Tree
from textual.widgets.tree import TreeNode

from py_agent.protocol import SessionSummary


def format_session_node_label(session: SessionSummary, *, active_thread_id: str) -> str:
    """Build a concise tree node label with branch label, run count, and active badge."""
    parts = [session.thread_id]
    if session.label is not None and len(session.label) > 0:
        parts.append(f"[{session.label}]")
    parts.append(f"({session.run_count} runs)")
    if session.thread_id == active_thread_id:
        parts.append("● active")
    return " ".join(parts)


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

    def compose(self) -> ComposeResult:
        """Render the centered session tree modal."""
        with Vertical(id="tree-dialog"):
            yield Static(
                "Session Tree — Enter to switch branch, Esc to close",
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

        self._attach_children(tree.root, None, children_map)
        tree.focus()

    def _attach_children(
        self,
        parent_node: TreeNode[str],
        parent_key: str | None,
        children_map: dict[str | None, list[SessionSummary]],
    ) -> None:
        for session in children_map.get(parent_key, []):
            label = format_session_node_label(session, active_thread_id=self._active_thread_id)
            child_list = children_map.get(session.thread_id, [])
            if len(child_list) > 0:
                branch_node = parent_node.add(label, data=session.thread_id, expand=True)
                self._attach_children(branch_node, session.thread_id, children_map)
            else:
                parent_node.add_leaf(label, data=session.thread_id)

    def on_tree_node_selected(self, event: Tree.NodeSelected[str]) -> None:
        """Dismiss the modal with the selected thread ID."""
        if event.node.data is not None:
            self.dismiss(event.node.data)

    def action_dismiss_modal(self) -> None:
        """Close the session tree modal without switching threads."""
        self.dismiss(None)
