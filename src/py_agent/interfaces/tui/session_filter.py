"""Search and order session summaries without UI state."""

from collections.abc import Sequence
from datetime import datetime

from py_agent.protocol import SessionSummary


def _timestamp_key(dt: datetime | None) -> float:
    return dt.timestamp() if dt is not None else float("-inf")


def _sort_sessions(sessions: Sequence[SessionSummary], mode: str) -> list[SessionSummary]:
    if mode == "runs":
        return sorted(
            sessions,
            key=lambda s: (-s.run_count, -_timestamp_key(s.last_started_at), s.thread_id),
        )
    if mode == "name":
        return sorted(
            sessions,
            key=lambda s: (session_title(s).lower(), s.thread_id),
        )
    return sorted(
        sessions,
        key=lambda s: (-_timestamp_key(s.last_started_at), s.thread_id),
    )


def _matches_session(session: SessionSummary, query: str, *, named_only: bool) -> bool:
    has_label = session.label is not None and len(session.label.strip()) > 0
    if named_only and not has_label:
        return False
    cleaned = query.strip().lower()
    if len(cleaned) == 0:
        return True
    return any(
        cleaned in value.lower()
        for value in (
            session.thread_id,
            session.label or "",
            session.preview or "",
            session.latest_prompt or "",
        )
    )


def session_title(session: SessionSummary) -> str:
    """Prefer the user's explicit title, then the first prompt, then the ID."""
    return session.label or session.preview or session.thread_id
