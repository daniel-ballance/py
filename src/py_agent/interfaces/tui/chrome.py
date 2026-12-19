"""Pi-inspired minimal TUI chrome: startup banner and two-line split footer formatting."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from textual.content import Content, Span
from textual.widgets import Static

from py_agent.config.providers import provider_label
from py_agent.protocol import ReasoningLevel, parse_reasoning_level

PY_BANNER_VERSION = "v0.1.0"
DEFAULT_REASONING_CYCLE: tuple[str, ...] = ("off", "low", "medium", "high")


def cycle_reasoning_label(current: str, allowed: Sequence[str] = DEFAULT_REASONING_CYCLE) -> str:
    """Advance reasoning effort strictly within the active model's allowed levels."""
    if len(allowed) == 0:
        return "off"
    try:
        idx = list(allowed).index(current)
    except ValueError:
        return allowed[0]
    return allowed[(idx + 1) % len(allowed)]


def reasoning_label_to_level(label: str) -> ReasoningLevel | None:
    """Convert a reasoning label string into a protocol ReasoningLevel, or None if invalid."""
    return parse_reasoning_level(label)


CONTEXT_WARN_PERCENT = 65
CONTEXT_CRIT_PERCENT = 85
COMPACT_THOUSAND = 1_000
COMPACT_TEN_THOUSAND = 10_000
COMPACT_MILLION = 1_000_000
MIN_FOOTER_GAP = 2
MIN_LEFT_COLUMN = 8

_LOGO_COLORS: dict[str, str] = {
    "L": "#5A9FD4",
    "D": "#306998",
    "Y": "#FFD43B",
}
_LOGO_GRID: tuple[str, ...] = (
    "LLL..",
    "D.Y.Y",
    "DDYYY",
    "D...Y",
    "D.YYY",
    ".....",
)


@dataclass(slots=True, frozen=True)
class FooterRenderData:
    """Data rendered across Py's two-line Pi-style status footer."""

    workspace: str
    model: str
    reasoning: str
    thread_id: str
    running: bool
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    context_fraction: float | None
    context_window_tokens: int | None
    queued_count: int
    plugin_badges: tuple[str, ...] = ()
    session_label: str | None = None


def shorten_workspace_path(raw_path: str) -> str:
    """Collapse the user's home directory prefix to `~` when applicable."""
    home = str(Path.home())
    if raw_path == home:
        return "~"
    prefix = f"{home}/"
    if raw_path.startswith(prefix):
        return f"~/{raw_path[len(prefix) :]}"
    return raw_path


def format_token_count(count: int) -> str:
    """Format integer token counts compactly (e.g. 5120 -> '5.1k', 200000 -> '200k')."""
    if count >= COMPACT_MILLION:
        return f"{count / COMPACT_MILLION:.1f}M"
    if count >= COMPACT_TEN_THOUSAND:
        return f"{round(count / COMPACT_THOUSAND)}k"
    if count >= COMPACT_THOUSAND:
        return f"{count / COMPACT_THOUSAND:.1f}k"
    return str(count)


def _join_spans(parts: Sequence[Content], sep: Content) -> Content:
    if len(parts) == 0:
        return Content("")
    pieces: list[Content] = [parts[0]]
    for part in parts[1:]:
        pieces.append(sep)
        pieces.append(part)
    return Content.assemble(*pieces)


def _truncate_content(content: Content, max_len: int) -> Content:
    if max_len <= 0:
        return Content("")
    if len(content) <= max_len:
        return content
    if max_len == 1:
        return Content("…", [Span(0, 1, "#565f89")])
    return Content.assemble(content[: max_len - 1], Content("…", [Span(0, 1, "#565f89")]))


def _align_row(left: Content, right: Content, width: int) -> Content:
    if len(right) == 0:
        return _truncate_content(left, width) if width > 0 else left
    if width <= 0:
        return Content.assemble(left, Content(" " * MIN_FOOTER_GAP), right)
    if len(left) + MIN_FOOTER_GAP + len(right) <= width:
        gap = width - len(left) - len(right)
        return Content.assemble(left, Content(" " * gap), right)

    min_left = min(len(left), max(MIN_LEFT_COLUMN, width // 3))
    if len(right) + MIN_FOOTER_GAP + min_left <= width:
        trimmed_left = _truncate_content(left, width - MIN_FOOTER_GAP - len(right))
        gap = max(1, width - len(trimmed_left) - len(right))
        return Content.assemble(trimmed_left, Content(" " * gap), right)

    allowed_left = max(0, min(len(left), (width - MIN_FOOTER_GAP) // 2))
    allowed_right = max(0, width - MIN_FOOTER_GAP - allowed_left)
    if allowed_left == 0:
        return _truncate_content(right, width)
    trimmed_left = _truncate_content(left, allowed_left)
    trimmed_right = _truncate_content(right, allowed_right)
    gap = max(1, width - len(trimmed_left) - len(trimmed_right))
    return Content.assemble(trimmed_left, Content(" " * gap), trimmed_right)


def _format_model_right(model: str, reasoning: str, *, include_provider: bool = True) -> Content:
    if ":" in model:
        provider, short_name = model.split(":", maxsplit=1)
        if include_provider:
            provider = provider_label(provider)
            pieces = [
                Content(f"({provider}) ", [Span(0, len(provider) + 3, "#565f89")]),
                Content(short_name, [Span(0, len(short_name), "#7aa2f7")]),
            ]
        else:
            pieces = [Content(short_name, [Span(0, len(short_name), "#7aa2f7")])]
    else:
        pieces = [Content(model, [Span(0, len(model), "#7aa2f7")])]
    if reasoning == "off":
        suffix = " • thinking off"
        pieces.append(Content(suffix, [Span(0, len(suffix), "#565f89")]))
    elif len(reasoning) > 0:
        suffix = f" • {reasoning}"
        pieces.append(Content(suffix, [Span(0, len(suffix), "#565f89")]))
    return Content.assemble(*pieces)


def _format_context_usage(fraction: float, window_tokens: int | None) -> Content:
    pct = fraction * 100.0
    pct_str = f"{pct:.1f}%" if window_tokens is not None else f"{round(pct)}%"
    text = (
        f"{pct_str}/{format_token_count(window_tokens)} (auto)"
        if window_tokens is not None
        else f"{pct_str} (auto)"
    )
    if pct >= CONTEXT_CRIT_PERCENT:
        color = "#f7768e"
    elif pct >= CONTEXT_WARN_PERCENT:
        color = "#e0af68"
    else:
        color = "#565f89"
    return Content(text, [Span(0, len(text), color)])


def _build_top_left(ws: str, label: str, extras: Sequence[str]) -> Content:
    primary: Content | None = None
    if len(ws) > 0:
        primary = Content(ws, [Span(0, len(ws), "#565f89")])
    if extras:
        badges = _join_spans(
            [Content(extra, [Span(0, len(extra), "#e0af68")]) for extra in extras],
            Content("  ", []),
        )
        primary = Content.assemble(primary, Content(" "), badges) if primary is not None else badges
    if len(label) > 0:
        lbl = Content(label, [Span(0, len(label), "#7aa2f7")])
        primary = (
            Content.assemble(primary, Content(" • ", [Span(0, 3, "#414868")]), lbl)
            if primary is not None
            else lbl
        )
    return primary if primary is not None else Content("")


def _format_footer_top_row(data: FooterRenderData, *, width: int) -> Content:
    state_text = "● running…" if data.running else "idle"
    right_parts = [
        Content(state_text, [Span(0, len(state_text), "#e0af68" if data.running else "#565f89")])
    ]
    if data.queued_count > 0:
        q_text = f"queued:{data.queued_count}"
        right_parts.append(Content(q_text, [Span(0, len(q_text), "#bb9af7")]))
    if len(data.thread_id) > 0:
        right_parts.append(Content(data.thread_id, [Span(0, len(data.thread_id), "#565f89")]))
    top_right = _join_spans(right_parts, Content(" · ", [Span(0, 3, "#414868")]))
    short_ws = shorten_workspace_path(data.workspace) if len(data.workspace) > 0 else ""
    label = data.session_label.strip() if data.session_label is not None else ""
    top_left = _build_top_left(short_ws, label, data.plugin_badges)
    if width > 0 and len(short_ws) > MIN_LEFT_COLUMN:
        overflow = len(top_left) + MIN_FOOTER_GAP + len(top_right) - width
        if overflow > 0:
            budget = max(MIN_LEFT_COLUMN, len(short_ws) - overflow)
            short_ws = f"…{short_ws[-(budget - 1) :]}"
            top_left = _build_top_left(short_ws, label, data.plugin_badges)
    return _align_row(top_left, top_right, width)


def build_footer_content(data: FooterRenderData, *, width: int) -> Content:
    """Build Pi's two-line footer: workspace (branch) above token/cache/context + model."""
    line_one = _format_footer_top_row(data, width=width)
    tok_text = f"↑{format_token_count(data.input_tokens)} ↓{format_token_count(data.output_tokens)}"
    bot_left_parts: list[Content] = [Content(tok_text, [Span(0, len(tok_text), "#565f89")])]
    if data.cached_input_tokens > 0:
        read_str = f"R{format_token_count(data.cached_input_tokens)}"
        bot_left_parts.append(Content(read_str, [Span(0, len(read_str), "#565f89")]))
        if data.input_tokens > 0:
            hit_pct = min(100.0, (data.cached_input_tokens / data.input_tokens) * 100.0)
            hit_str = f"CH{hit_pct:.1f}%"
            bot_left_parts.append(Content(hit_str, [Span(0, len(hit_str), "#565f89")]))
    if data.context_fraction is not None:
        bot_left_parts.append(
            _format_context_usage(data.context_fraction, data.context_window_tokens)
        )

    elif data.context_window_tokens is not None:
        bot_left_parts.append(Content(f"ctx {format_token_count(data.context_window_tokens)}"))
    bot_left = _join_spans(bot_left_parts, Content(" ", []))
    bot_right = _format_model_right(data.model, data.reasoning, include_provider=True)
    if width > 0 and len(bot_left) + MIN_FOOTER_GAP + len(bot_right) > width:
        bot_right = _format_model_right(data.model, data.reasoning, include_provider=False)
    line_two = _align_row(bot_left, bot_right, width)
    return Content.assemble(line_one, Content("\n"), line_two)


def _render_pixel_cell(top: str, bottom: str) -> Content:
    match _LOGO_COLORS.get(top), _LOGO_COLORS.get(bottom):
        case None, None:
            return Content(" ")
        case str() as top_c, None:
            return Content("▀", [Span(0, 1, top_c)])
        case None, str() as bot_c:
            return Content("▄", [Span(0, 1, bot_c)])
        case str() as top_c, str() as bot_c if top_c == bot_c:
            return Content("█", [Span(0, 1, top_c)])
        case str() as top_c, str() as bot_c:
            return Content("▀", [Span(0, 1, f"{top_c} on {bot_c}")])


def _render_py_logo_rows() -> tuple[Content, Content, Content]:
    rows: list[Content] = []
    for row_idx in range(0, len(_LOGO_GRID), 2):
        top_row = _LOGO_GRID[row_idx]
        bot_row = _LOGO_GRID[row_idx + 1]
        cells = [_render_pixel_cell(top, bot) for top, bot in zip(top_row, bot_row, strict=True)]
        rows.append(Content.assemble(*cells))
    return rows[0], rows[1], rows[2]


def build_welcome_content(
    *,
    workspace: str,
    skills: Sequence[str],
    plugins: Sequence[str],
    files: Sequence[str] = (),
) -> Content:
    """Build the compact Pi-style startup block with the 5x5 Py pixel emblem and resources."""
    ws_display = shorten_workspace_path(workspace)
    logo_r0, logo_r1, logo_r2 = _render_py_logo_rows()
    hint1 = "  esc cancel · ctrl+cx2 quit · ! client shell · shift+tab think · ctrl+vx2 paste"
    hint2 = "  ctrl+l model · ctrl+p cycle · ctrl+o tools · ctrl+t thinking · / commands"
    row1 = Content.assemble(
        logo_r0,
        Content("  py", [Span(2, 4, "bold #c0caf5")]),
        Content(f" {PY_BANNER_VERSION}", [Span(0, len(PY_BANNER_VERSION) + 1, "#565f89")]),
        Content(f"  ·  workspace: {ws_display}", [Span(0, len(ws_display) + 16, "#565f89")]),
    )
    row2 = Content.assemble(logo_r1, Content(hint1, [Span(0, len(hint1), "#565f89")]))
    row3 = Content.assemble(logo_r2, Content(hint2, [Span(0, len(hint2), "#565f89")]))
    lines: list[Content] = [row1, row2, row3]

    sections: list[tuple[str, Sequence[str]]] = [
        ("Context", [name for name in ("AGENTS.md", "CLAUDE.md", "README.md") if name in files]),
        ("Skills", skills),
        ("Plugins", plugins),
    ]
    for title, items in sections:
        if len(items) == 0:
            continue
        header = f"[{title}]"
        body = f"  {', '.join(items)}"
        lines.append(Content(""))
        lines.append(Content(header, [Span(0, len(header), "#e0af68")]))
        lines.append(Content(body, [Span(0, len(body), "#a9b1d6")]))

    return _join_spans(lines, Content("\n"))


class WelcomeBanner(Static):
    """Scrollable Pi-style startup summary mounted at the top of the transcript."""

    can_focus = False

    def __init__(self, workspace: str) -> None:
        super().__init__(
            build_welcome_content(workspace=workspace, skills=(), plugins=()),
            id="welcome-banner",
            classes="welcome-banner",
            markup=False,
        )

    def refresh_banner(
        self,
        *,
        workspace: str,
        skills: Sequence[str],
        plugins: Sequence[str],
        files: Sequence[str] = (),
    ) -> None:
        """Update the startup block with resolved runtime workspace, skills, and plugins."""
        self.update(
            build_welcome_content(workspace=workspace, skills=skills, plugins=plugins, files=files)
        )


def format_context_line(used: int | None, window: int | None) -> str:
    if used is not None and window is not None and window > 0:
        pct = (used / window) * 100.0
        return f"{format_token_count(used)} / {format_token_count(window)} ({pct:.1f}%)"
    if window is not None and window > 0:
        return f"window {format_token_count(window)}"
    if used is not None:
        return format_token_count(used)
    return "n/a"
