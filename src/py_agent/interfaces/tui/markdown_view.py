"""Markdown widget subclass with OSC 8 hyperlinks and fenced code block language headers."""

import ast
from contextlib import suppress
from typing import override

from textual.app import ComposeResult
from textual.content import Content, Span
from textual.css.query import NoMatches
from textual.style import Style
from textual.widgets import Label, Markdown, Static
from textual.widgets.markdown import MarkdownBlock, MarkdownFence

from py_agent.config import is_ssh_session


def add_osc8_links(content: Content) -> Content:
    """Attach OSC 8 Style(link=href) spans alongside Textual @click link metadata."""
    existing_links: set[tuple[int, int, str]] = {
        (span.start, span.end, span.style.link)
        for span in content.spans
        if isinstance(span.style, Style) and span.style.link is not None
    }
    extra_spans: list[Span] = []
    for span in content.spans:
        style = span.style
        if not isinstance(style, Style):
            continue
        click = style.meta.get("@click")
        if not isinstance(click, str) or not (click.startswith("link(") and click.endswith(")")):
            continue
        try:
            href = ast.literal_eval(click[5:-1])
        except SyntaxError, ValueError:
            continue
        if not isinstance(href, str) or len(href) == 0:
            continue
        key = (span.start, span.end, href)
        if key not in existing_links:
            existing_links.add(key)
            extra_spans.append(Span(span.start, span.end, Style(link=href, underline=True)))
    if len(extra_spans) == 0:
        return content
    return Content(content.plain, [*content.spans, *extra_spans])


def parse_fence_language(info: str) -> str:
    """Extract the clean language tag from a Markdown code fence info string."""
    parts = info.strip().split()
    return parts[0] if len(parts) > 0 else ""


class PyMarkdownFence(MarkdownFence):
    """Fenced code block displaying a subtle language label at the top when specified."""

    @override
    @classmethod
    def highlight(
        cls,
        code: str,
        language: str,
        ansi: bool = False,
        dark: bool = False,
    ) -> Content:
        """Keep rich truecolor syntax highlighting even when PyApp enables ansi_color=True."""
        _ = ansi
        return super().highlight(code, language, ansi=False, dark=dark)

    def compose(self) -> ComposeResult:
        """Yield an optional language header above the syntax-highlighted code content."""
        lang = parse_fence_language(self.lexer)
        header = Static(lang, id="code-lang", classes="code-lang-header", markup=False)
        header.display = len(lang) > 0
        yield header
        yield Label(self._highlighted_code, id="code-content", expand=True)

    async def _update_from_block(self, block: MarkdownBlock) -> None:
        await super()._update_from_block(block)
        if isinstance(block, MarkdownFence):
            lang = parse_fence_language(block.lexer)
            with suppress(NoMatches):
                header = self.query_one("#code-lang", Static)
                header.update(lang)
                header.display = len(lang) > 0


class PyMarkdown(Markdown):
    """Markdown widget with OSC 8 hyperlinks and language-labeled fenced code blocks."""

    def __init__(self, markdown: str | None = None, *, classes: str | None = None) -> None:
        self.BLOCKS = {**Markdown.BLOCKS, "fence": PyMarkdownFence}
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
