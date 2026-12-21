"""SHIM(textual): Label a Markdown fence with its language through MarkdownFence's internals.

`MarkdownFence` keeps its highlighted code in the private `_highlighted_code` attribute and
updates a streamed fence in place through the private `_update_from_block` method. Textual has no
public hook to add a widget to a fence or to follow its language as it streams, so the labelled
fence overrides both.

Remove when: review-by: 2027-06-01
"""

from contextlib import suppress
from typing import override

from markdown_it.token import Token
from textual.app import ComposeResult
from textual.content import Content
from textual.css.query import NoMatches
from textual.widgets import Label, Markdown, Static
from textual.widgets.markdown import MarkdownBlock, MarkdownFence


def parse_fence_language(info: str) -> str:
    """Extract the clean language tag from a Markdown code fence info string."""
    parts = info.strip().split()
    return parts[0] if len(parts) > 0 else ""


class PyMarkdownFence(MarkdownFence):
    """Fenced code block displaying a subtle language label at the top when specified."""

    def __init__(self, markdown: Markdown, token: Token, code: str) -> None:
        super().__init__(markdown, token, code)
        self._highlight_key = (self.code, self.lexer, self.app.current_theme.dark)
        self._shown_lang = parse_fence_language(self.lexer)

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
        header = Static(self._shown_lang, id="code-lang", classes="code-lang-header", markup=False)
        header.display = len(self._shown_lang) > 0
        yield header
        yield Label(self._highlighted_code, id="code-content", expand=True)

    @override
    def notify_style_update(self) -> None:
        """Skip redundant Pygments re-highlighting when code, lexer, and dark mode are unchanged."""
        key = (self.code, self.lexer, self.app.current_theme.dark)
        if key == self._highlight_key:
            super(MarkdownFence, self).notify_style_update()
            return
        self._highlight_key = key
        super().notify_style_update()

    @override
    def set_content(self, content: Content) -> None:
        """Update highlighted code, skipping layout when width and line count are unchanged."""
        self._content = content
        with suppress(NoMatches):
            label = self.query_one("#code-content", Label)
            existing = label.content
            if (
                isinstance(existing, Content)
                and existing.plain == content.plain
                and existing.spans == content.spans
            ):
                return
            layout = True
            container_w = self.outer_size.width - self.styles.gutter.width
            label_outer, label_gutter = label.outer_size, label.styles.gutter
            label_w = label_outer.width - label_gutter.width
            label_h = label_outer.height - label_gutter.height
            if (
                label.is_mounted
                and label.display
                and container_w > 0
                and label_w > 0
                and label_h > 0
            ):
                rules = label.styles.get_rules()
                new_w = max(container_w, content.get_optimal_width(rules, container_w))
                new_h = content.get_height(rules, new_w)
                layout = new_w != label_w or new_h != label_h
            label.update(content, layout=layout)

    async def _update_from_block(self, block: MarkdownBlock) -> None:
        if isinstance(block, MarkdownFence):
            self.code = block.code
            self.lexer = block.lexer
            self._highlight_key = (block.code, block.lexer, self.app.current_theme.dark)
            await super()._update_from_block(block)
            lang = parse_fence_language(block.lexer)
            if lang != self._shown_lang:
                had_lang = len(self._shown_lang) > 0
                self._shown_lang = lang
                with suppress(NoMatches):
                    header = self.query_one("#code-lang", Static)
                    has_lang = len(lang) > 0
                    header.update(lang, layout=had_lang != has_lang)
                    header.display = has_lang
            return
        await super()._update_from_block(block)
