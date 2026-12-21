"""Markdown widget subclass with OSC 8 hyperlinks and fenced code block language headers."""

from textual.content import Content
from textual.widgets import Markdown
from textual.widgets.markdown import MarkdownBlock

from py_agent._shims.textual_markdown_fence import PyMarkdownFence, parse_fence_language
from py_agent._shims.textual_markdown_stream import STREAM_BLOCKS
from py_agent._shims.textual_osc8_links import add_osc8_links
from py_agent.config import is_ssh_session


class PyMarkdown(Markdown):
    """Markdown widget with OSC 8 hyperlinks and language-labeled fenced code blocks."""

    def __init__(self, markdown: str | None = None, *, classes: str | None = None) -> None:
        self.BLOCKS = {**Markdown.BLOCKS, **STREAM_BLOCKS, "fence": PyMarkdownFence}
        super().__init__(markdown, classes=classes, open_links=False)

    def on_mount(self) -> None:
        """Schedule OSC 8 hyperlink injection once initial Markdown blocks are mounted."""
        self.call_after_refresh(self.refresh_links)

    def refresh_links(self) -> None:
        """Ensure all rendered MarkdownBlock descendants carry OSC 8 hyperlink spans."""
        for block in self.query(MarkdownBlock):
            self._patch_block(block)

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


__all__ = ["PyMarkdown", "PyMarkdownFence", "add_osc8_links", "parse_fence_language"]
