"""Fit model picker columns to the option viewport, reserving metadata first."""

from collections.abc import Callable, Sequence

from textual.content import Content
from textual.widgets import OptionList

from py_agent.config.providers import provider_label
from py_agent.interfaces.tui.chrome.chrome import format_token_count
from py_agent.protocol import ModelCatalogEntry


def _column(text: str, width: int) -> str:
    value = Content(text).truncate(width, ellipsis=True)
    return value.plain + " " * (width - value.cell_length)


def _labels(models: Sequence[ModelCatalogEntry], width: int) -> dict[str, str]:
    """Grow the suffix for colliding variants sharing a trailing date or version."""
    labels = {m.model_id: _column(m.model_id, width) for m in models}
    groups: dict[str, list[str]] = {}
    for name, label in labels.items():
        groups.setdefault(label, []).append(name)
    for names in groups.values():
        if len(names) == 1 or width == 1:
            continue
        for length in range(min(5, width - 1), width):
            variants = {}
            for name in names:
                suffix = name[-length:]
                remaining = width - Content(suffix).cell_length
                if remaining > 0:
                    variants[name] = _column(name, remaining) + suffix
            if len(set(variants.values())) == len(names):
                labels.update(variants)
                break
    return labels


def model_rows(
    options: OptionList,
    models: Sequence[ModelCatalogEntry],
    current: str,
    scoped: set[str],
    fast: Callable[[ModelCatalogEntry], bool],
) -> list[tuple[str, Content]]:
    padding = options.get_component_styles("option-list--option").padding.width
    width = options.content_size.width - options.styles.scrollbar_size_vertical - padding
    providers = [f"[{provider_label(m.provider)}]" for m in models]
    tails = []
    for m in models:
        cw = m.context_window
        tail = f"{format_token_count(cw):>5}" if cw is not None and cw > 0 else "     "
        if m.reasoning_levels:
            tail += " think"
        if fast(m):
            tail += " · Fast*"
        tails.append(tail)
    available = width - 6 - max((Content(t).cell_length for t in tails), default=0)
    prov_w = max(1, min(max((Content(p).cell_length for p in providers), default=0), available - 6))
    name_w = max(
        1,
        min(max((Content(m.model_id).cell_length for m in models), default=0), available - prov_w),
    )
    labels = _labels(models, name_w)
    rows = []
    for m, provider, tail in zip(models, providers, tails, strict=True):
        mark = "▸" if m.spec == current else ("★" if m.spec in scoped else " ")
        prompt = Content.assemble(
            f"{mark} ",
            (labels[m.model_id], "bold"),
            (f"  {_column(provider, prov_w)}  {tail}", "#7a84a8"),
        )
        rows.append((m.spec, prompt))
    return rows
