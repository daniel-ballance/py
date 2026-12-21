"""SHIM(textual): Recover link targets from Textual's Markdown click actions for OSC 8.

Textual emits an internal link action in span metadata. Until Markdown exposes the target
on the span itself, mirror recognized actions as terminal hyperlinks and keep the action.

Remove when: review-by: 2027-06-01
"""

import ast

from textual.content import Content, Span
from textual.style import Style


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
