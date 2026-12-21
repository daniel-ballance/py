"""Markdown widget subclass with OSC 8 hyperlinks and fenced code block language headers."""

from functools import cache

from markdown_it import MarkdownIt
from markdown_it.rules_core import StateCore
from textual.content import Content
from textual.widgets import Markdown, Static
from textual.widgets.markdown import MarkdownBlock

from py_agent._shims.textual.markdown_fence import PyMarkdownFence, parse_fence_language
from py_agent._shims.textual.markdown_stream import STREAM_BLOCKS
from py_agent._shims.textual.osc8_links import add_osc8_links
from py_agent.config import is_ssh_session


def same_content(left: object, right: object) -> bool:
    """Compare Static contents including Content spans (Content.__eq__ ignores spans)."""
    if isinstance(left, Content) and isinstance(right, Content):
        return left.plain == right.plain and left.spans == right.spans
    return isinstance(left, str) and isinstance(right, str) and left == right


def update_static(widget: Static, content: Content | str) -> bool:
    """Update a Static widget, skipping no-ops and layout when wrapped dimensions are unchanged."""
    if same_content(widget.content, content):
        return False
    layout = True
    if widget.is_mounted and widget.display:
        outer, styles = widget.outer_size, widget.styles
        gutter = styles.gutter
        width, height = outer.width - gutter.width, outer.height - gutter.height
        width_auto = styles.width is not None and styles.width.is_auto
        if width > 0 and height > 0 and not width_auto:
            if styles.height is not None and styles.height.is_cells:
                layout = False
            else:
                visual = content if isinstance(content, Content) else Content(content)
                if visual.get_height(styles.get_rules(), width) == height:
                    layout = False
    widget.update(content, layout=layout)
    return True


def _keep_line_breaks(state: StateCore) -> None:
    for token in state.tokens:
        for child in token.children or ():
            if child.type == "softbreak":
                child.type = "hardbreak"


def _parser() -> MarkdownIt:
    """Build a GitHub-style parser that shows a single newline as a line break.

    Models and people put one item per line without a blank line between them. Standard Markdown
    joins those lines into one paragraph, which reads as a run-on sentence in a terminal.
    """
    parser = MarkdownIt("gfm-like")
    parser.core.ruler.push("py_line_breaks", _keep_line_breaks)
    return parser


class PyMarkdown(Markdown):
    """Markdown widget with OSC 8 hyperlinks and language-labeled fenced code blocks."""

    def __init__(self, markdown: str | None = None, *, classes: str | None = None) -> None:
        self.BLOCKS = {**Markdown.BLOCKS, **STREAM_BLOCKS, "fence": PyMarkdownFence}
        self._parsers = cache(_parser)
        super().__init__(markdown, classes=classes, open_links=False, parser_factory=self._parsers)

    def on_mount(self) -> None:
        """Settle the initial document once its Markdown blocks are mounted."""
        self.call_after_refresh(self.settle)

    def settle(self) -> None:
        """Give rendered links OSC 8 spans and drop the parser until the document changes again.

        A parser is about 200 KB. Keeping one per message would hold it for the whole session,
        and a later edit builds a fresh one in a fraction of a millisecond.
        """
        for block in self.query(MarkdownBlock):
            self._patch_block(block)
        self._parsers.cache_clear()

    def on_markdown_link_clicked(self, event: Markdown.LinkClicked) -> None:
        """Open links locally, or copy via OSC 52 over SSH so remote hosts never launch browsers."""
        event.stop()
        if is_ssh_session():
            self.app.copy_to_clipboard(event.href)
            return
        self.app.open_url(event.href)

    @staticmethod
    def _patch_block(block: MarkdownBlock) -> None:
        current = block.content
        if isinstance(current, Content):
            updated = add_osc8_links(current)
            if updated is not current:
                block.set_content(updated)


__all__ = [
    "PyMarkdown",
    "PyMarkdownFence",
    "add_osc8_links",
    "parse_fence_language",
    "same_content",
    "update_static",
]
