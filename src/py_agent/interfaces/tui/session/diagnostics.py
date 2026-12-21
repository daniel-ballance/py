"""Formatting for `/session` prompt-cache and speculative-read diagnostics."""

from collections.abc import Sequence

from py_agent.interfaces.tui.chrome.chrome import format_token_count, model_display_name
from py_agent.protocol import CacheDropReason, CacheStats, WorkDiagnostics

_DROP_REASON_LABELS: dict[CacheDropReason, str] = {
    "likely_expiry": "likely expiry",
    "compaction": "compaction",
    "unexplained": "unexplained",
    "unknown": "unknown",
}


def _format_cache_entry(prefix: str, entry: CacheStats) -> str:
    reused = (
        f"reused {format_token_count(entry.reused_tokens)}"
        if entry.reused_tokens is not None
        else "reused unknown"
    )
    parts = [model_display_name(entry.model), reused]
    if entry.last_drop is not None:
        drop = entry.last_drop
        reason = _DROP_REASON_LABELS[drop.reason]
        parts.append(
            f"drop {format_token_count(drop.previous_tokens)}"
            f" -> {format_token_count(drop.reused_tokens)} ({reason})"
        )
    return f"{prefix}{' · '.join(parts)}"


def format_diagnostics_lines(diagnostics: Sequence[WorkDiagnostics]) -> list[str]:
    """Render concise `/session` lines for parent and delegated diagnostics."""
    lines: list[str] = []
    for work in diagnostics:
        delegated = work.scope == "delegated"
        cache_prefix = "Delegated cache: " if delegated else "Cache:     "
        lines.extend(_format_cache_entry(cache_prefix, entry) for entry in work.cache)
        if work.claimed > 0 or work.misses > 0 or work.evictions > 0:
            spec_prefix = "Delegated speculative reads: " if delegated else "Speculative reads: "
            lines.append(
                f"{spec_prefix}claimed {work.claimed} ({work.ready_at_claim} ready)"
                f" · misses {work.misses} · evictions {work.evictions}"
            )
    return lines
