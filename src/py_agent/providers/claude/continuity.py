"""Resume a saved Claude Code session from Py's history instead of replaying it as text.

Every Claude response records the Claude Code session and transcript message it ended on, plus a
digest of itself and the history before it. A fresh process resumes that session only while the
digest still matches, so compaction, edits or a rewind in Py fall back to a bounded text replay
rather than continuing from a transcript Py no longer agrees with.
"""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic_ai.messages import ModelMessage, ModelResponse
lazy from claude_agent_sdk import get_session_info, get_session_messages

from py_agent._shims.pydantic_ai_slim.private import response_digest_matches

SESSION_ID_KEY = "claude_session_id"
MESSAGE_UUID_KEY = "claude_message_uuid"
RESUMED_FROM_KEY = "claude_resumed_from"


@dataclass(frozen=True, slots=True)
class ResumePlan:
    """A saved Claude Code session to resume, and where Py's history last agreed with it.

    `fork` is True when the transcript runs past the anchor, so it is resumed there as a fork.
    """

    session_id: str
    message_uuid: str
    anchor_index: int
    cwd: str | None
    fork: bool


def continuation_id(session_id: str, message_uuid: str) -> str:
    """Bind a response digest to the transcript position it can be resumed from."""
    return f"{session_id}:{message_uuid}"


def resume_ids(details: Mapping[str, object] | None) -> tuple[str, str] | None:
    """Return `(session_id, message_uuid)` recorded on a Claude response, if complete."""
    if details is None:
        return None
    session_id = details.get(SESSION_ID_KEY)
    message_uuid = details.get(MESSAGE_UUID_KEY)
    if isinstance(session_id, str) and isinstance(message_uuid, str):
        return session_id, message_uuid
    return None


def find_anchor(messages: Sequence[ModelMessage]) -> tuple[int, str, str] | None:
    """Find the newest digested Claude response whose history is unchanged since it was made."""
    for index in range(len(messages) - 1, -1, -1):
        msg = messages[index]
        if not isinstance(msg, ModelResponse) or msg.history_digest is None:
            continue
        ids = resume_ids(msg.provider_details)
        if ids is None:
            continue
        if not response_digest_matches(messages[:index], msg, continuation_id(*ids)):
            return None
        return index, *ids
    return None


def _locate(session_id: str, message_uuid: str) -> tuple[str | None, bool] | None:
    info = get_session_info(session_id)
    if info is None:
        return None
    transcript = get_session_messages(session_id, directory=info.cwd)
    if not any(entry.uuid == message_uuid for entry in transcript):
        return None
    return info.cwd, transcript[-1].uuid != message_uuid


async def plan_resume(messages: Sequence[ModelMessage]) -> ResumePlan | None:
    """Plan a resume of the session behind the newest verified Claude response, if it exists."""
    anchor = find_anchor(messages)
    if anchor is None:
        return None
    index, session_id, message_uuid = anchor
    try:
        located = await asyncio.to_thread(_locate, session_id, message_uuid)
    except OSError, ValueError:
        return None
    if located is None:
        return None
    cwd, fork = located
    return ResumePlan(
        session_id=session_id,
        message_uuid=message_uuid,
        anchor_index=index,
        cwd=cwd,
        fork=fork,
    )
