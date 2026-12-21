"""Pi-inspired minimal TUI chrome: startup banner and two-line split footer formatting."""

from collections.abc import Sequence
from dataclasses import dataclass

from textual.content import Content, Span

from py_agent.config.providers import is_subscription_model, provider_label
from py_agent.interfaces.tui.chrome.banner import (
    PY_BANNER_VERSION,
    WelcomeBanner,
    build_welcome_content,
    shorten_workspace_path,
)
from py_agent.protocol import ReasoningLevel, parse_reasoning_level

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
    status: str = ""
    cost_usd: float = 0.0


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


def model_display_name(spec: str) -> str:
    """Name a model the way the footer does: `(chatgpt) gpt-6.3-astra`."""
    if ":" not in spec:
        return spec
    provider, name = spec.split(":", maxsplit=1)
    return f"({provider_label(provider)}) {name}"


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


_STATUS_MARKS: dict[str, str] = {"▸": "#e0af68", "?": "#bb9af7", "✓": "#9ece6a", "✗": "#f7768e"}


def _format_status(text: str) -> Content:
    """Dim plugin status text, keeping state marks coloured so counts read at a glance."""
    marks = [Span(i, i + 1, _STATUS_MARKS[c]) for i, c in enumerate(text) if c in _STATUS_MARKS]
    return Content(text, [Span(0, len(text), "#565f89"), *marks])


def _format_cost(data: FooterRenderData) -> Content:
    """Pi's spend figure: API-rate estimate, marked `(sub)` when a subscription serves it."""
    text = f"${data.cost_usd:.3f}" + (" (sub)" if is_subscription_model(data.model) else "")
    return Content(text, [Span(0, len(text), "#565f89")])


def _format_footer_top_row(data: FooterRenderData, *, width: int) -> Content:
    state_text = "▸ running…" if data.running else "idle"
    right_parts = [_format_status(status)] if (status := data.status.strip()) else []
    right_parts.append(
        Content(state_text, [Span(0, len(state_text), "#e0af68" if data.running else "#565f89")])
    )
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
    bot_left_parts: list[Content] = []
    if data.input_tokens > 0 or data.output_tokens > 0:
        tok = f"↑{format_token_count(data.input_tokens)} ↓{format_token_count(data.output_tokens)}"
        bot_left_parts.append(Content(tok, [Span(0, len(tok), "#565f89")]))
    if data.cached_input_tokens > 0:
        read_str = f"R{format_token_count(data.cached_input_tokens)}"
        bot_left_parts.append(Content(read_str, [Span(0, len(read_str), "#565f89")]))
    if data.cost_usd > 0:
        bot_left_parts.append(_format_cost(data))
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


def format_context_line(used: int | None, window: int | None) -> str:
    if used is not None and window is not None and window > 0:
        pct = (used / window) * 100.0
        return f"{format_token_count(used)} / {format_token_count(window)} ({pct:.1f}%)"
    if window is not None and window > 0:
        return f"window {format_token_count(window)}"
    if used is not None:
        return format_token_count(used)
    return "n/a"


__all__ = [
    "PY_BANNER_VERSION",
    "FooterRenderData",
    "WelcomeBanner",
    "build_footer_content",
    "build_welcome_content",
    "cycle_reasoning_label",
    "format_context_line",
    "format_token_count",
    "model_display_name",
    "reasoning_label_to_level",
    "shorten_workspace_path",
]
