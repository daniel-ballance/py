"""Width-aware rows for the inline slash/@file popup, scrolled to keep the selection visible."""

from collections.abc import Sequence

from textual.content import Content, Span

VISIBLE_ROWS = 8
MAX_NAME_COLUMN = 24
MIN_DESCRIPTION_WIDTH = 12
_PREFIX_WIDTH = 2
_SELECTED_STYLES = ("bold #e0af68", "bold #7aa2f7", "#a9b1d6")
_ROW_STYLES = ("#565f89", "#c0caf5", "#565f89")


def visible_window(total: int, selected: int, rows: int = VISIBLE_ROWS) -> tuple[int, int]:
    """Return the `[start, end)` slice that keeps `selected` on screen, scrolling like Pi."""
    if total <= rows:
        return 0, total
    start = min(max(0, selected - rows // 2), total - rows)
    return start, start + rows


def _clip(text: str, width: int) -> str:
    if width <= 0:
        return ""
    return text if len(text) <= width else f"{text[: max(0, width - 1)]}…"


def _row(label: str, description: str, *, selected: bool, name_width: int, width: int) -> Content:
    prefix = "▸ " if selected else "  "
    room = width - _PREFIX_WIDTH if width > 0 else 10_000
    show_desc = len(description) > 0 and room - name_width >= MIN_DESCRIPTION_WIDTH
    name = _clip(label, room)
    name_col = f"{name:<{name_width}}" if show_desc else name
    desc = _clip(description, room - len(name_col)) if show_desc else ""
    styles = _SELECTED_STYLES if selected else _ROW_STYLES
    return Content.assemble(
        Content(prefix, [Span(0, len(prefix), styles[0])]),
        Content(name_col, [Span(0, len(name_col), styles[1])]),
        Content(desc, [Span(0, len(desc), styles[2])]),
    )


def render_menu(entries: Sequence[tuple[str, str]], selected: int, width: int) -> Content:
    """Render a window of `(label, description)` entries with a position counter when scrolled."""
    start, end = visible_window(len(entries), selected)
    shown = entries[start:end]
    longest = max((len(label) for label, desc in shown if desc), default=0)
    name_width = min(MAX_NAME_COLUMN, longest + 2)
    rows = [
        _row(label, desc, selected=start + idx == selected, name_width=name_width, width=width)
        for idx, (label, desc) in enumerate(shown)
    ]
    if len(entries) > len(shown):
        counter = f"  ({selected + 1}/{len(entries)})"
        rows.append(Content(counter, [Span(0, len(counter), "#565f89")]))
    return Content("\n").join(rows)
