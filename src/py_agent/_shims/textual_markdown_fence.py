"""SHIM(textual): Label a Markdown fence with its language through MarkdownFence's internals.

`MarkdownFence` keeps its highlighted code in the private `_highlighted_code` attribute and
updates a streamed fence in place through the private `_update_from_block` method. Textual has no
public hook to add a widget to a fence or to follow its language as it streams, so the labelled
fence overrides both.

Remove when: review-by: 2027-06-01
"""

from contextlib import suppress
from typing import override

from textual.app import ComposeResult
from textual.content import Content
from textual.css.query import NoMatches
from textual.widgets import Label, Static
from textual.widgets.markdown import MarkdownBlock, MarkdownFence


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
