"""Search, scope and describe entries from the runtime's model catalog."""

from collections.abc import Sequence
from fnmatch import fnmatchcase

from py_agent.config.providers import canonical_model_spec
from py_agent.interfaces.tui.chrome.chrome import format_token_count
from py_agent.protocol import ModelCatalogEntry

_SEPS = frozenset("/:-_. ")
type _Catalog = Sequence[ModelCatalogEntry]
type _StrSeq = Sequence[str]


def fuzzy_match_score(query: str, text: str) -> int:
    """Score a fuzzy match of query against text (0 for no match, higher for stronger match)."""
    q, t = query.strip().lower(), text.strip().lower()
    if not q or not t:
        return 1 if not q and t else 0
    if q == t:
        return 1000
    if t.startswith(q):
        return max(500, 800 - (len(t) - len(q)))
    if (idx := t.find(q)) >= 0:
        return max(200, 400 - idx)
    pos = streak = bonus = 0
    for ch in q:
        if (found := t.find(ch, pos)) < 0:
            return 0
        streak = streak + 1 if found == pos else 0
        hit = not found or t[found - 1] in _SEPS
        bonus += 10 + streak * 2 if found == pos else (8 if hit else 0)
        pos = found + 1
    return min(199, max(1, 40 + bonus - (len(t) - len(q))))


def resolve_model_query(
    query: str, models: _Catalog
) -> tuple[ModelCatalogEntry | None, list[ModelCatalogEntry]]:
    """Resolve a model query to an exact/unique match and ranked candidate list."""
    if not (low := canonical_model_spec(query.strip().lower())):
        return None, list(models)
    if exact := next((m for m in models if m.spec.lower() == low), None):
        return exact, [exact]
    if hits := [m for m in models if m.model_id.lower() == low]:
        return (hits[0] if len(hits) == 1 else None), hits
    toks = low.split()
    scored = []
    for i, m in enumerate(models):
        pts = [max(fuzzy_match_score(t, f) for f in (m.spec, m.model_id, m.provider)) for t in toks]
        if all(pts):
            scored.append((-sum(pts), i, m))
    ranked = [m for _s, _i, m in sorted(scored)]
    return (ranked[0] if len(ranked) == 1 else None), ranked


def resolve_scoped(models: _Catalog, patterns: _StrSeq) -> list[ModelCatalogEntry]:
    if not patterns:
        return list(models)
    ordered, seen = [], set[str]()
    for pat in map(canonical_model_spec, map(str.strip, patterns)):
        for m in models:
            if m.spec not in seen and (m.spec == pat or fnmatchcase(m.spec, pat)):
                seen.add(m.spec)
                ordered.append(m)
    return ordered


def cycle_scoped_model(
    current: str, models: _Catalog, scoped_patterns: _StrSeq, *, delta: int = 1
) -> ModelCatalogEntry | None:
    """Return the next or previous model in the resolved scoped cycle, wrapping around."""
    if not (ordered := resolve_scoped(models, scoped_patterns)):
        return None
    low = canonical_model_spec(current.lower())
    idx = next((i for i, m in enumerate(ordered) if m.spec.lower() == low), None)
    pos = (idx + delta) % len(ordered) if idx is not None else (0 if delta >= 0 else -1)
    return ordered[pos]


def model_details(entry: ModelCatalogEntry, *, fast: bool, picker: bool = False) -> str:
    """Distinguish local requests from capabilities last reported by the provider."""
    parts = []
    if entry.reasoning_levels:
        parts.append("Effort " + " / ".join(entry.reasoning_levels))
    if entry.max_context_window is not None and entry.context_window != entry.max_context_window:
        parts.append(f"Max {format_token_count(entry.max_context_window)}")
    lines = [" · ".join(parts)] if parts else []
    if fast or entry.fast_supported is True or entry.fast_mode:
        speed = "Fast requested (premium usage)" if fast else "Standard"
        if picker:
            speed += " · Ctrl+F " + ("standard" if fast else "Fast (premium)")
        lines.append(speed)
    if entry.daybreak_available is not None:
        status = "offered" if entry.daybreak_available else "unavailable"
        lines.append(f"Daybreak {status} (catalog only)")
    return "\n".join(lines)
