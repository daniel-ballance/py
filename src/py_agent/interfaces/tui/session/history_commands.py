"""Fork and compaction slash-command helpers with typed busy-session handoff."""

from dataclasses import dataclass

from py_agent.interfaces.tui.modals.model_modal import ModelSelectionResult
from py_agent.interfaces.tui.session.ops import format_compaction_notice
from py_agent.protocol import AgentRuntime, ConcurrentRunError, ForkResult


@dataclass(frozen=True, slots=True)
class BusyCompaction:
    """Parameters captured when /compact hits an active writer on another client."""

    thread_id: str
    focus: str | None
    model_override: str | None
    fast_mode: bool | None


def format_fork_notice(result: ForkResult) -> str:
    """Render a consistent lineage notice for explicit and busy-triggered forks."""
    suffix = f" [{result.label}]" if result.label is not None else ""
    return (
        f"Forked {result.parent_thread_id} -> {result.thread_id}{suffix} "
        f"({result.message_count} messages)"
    )


async def execute_fork(
    runtime: AgentRuntime, thread_id: str, label: str
) -> tuple[ForkResult | None, str | None]:
    """Fork the active session, returning either the ForkResult or an error message."""
    if len(thread_id) == 0:
        return None, "No active session to fork."
    try:
        result = await runtime.fork_session(thread_id, label=label if len(label) > 0 else None)
    except LookupError as exc:
        return None, str(exc)
    return result, None


async def execute_compact(
    runtime: AgentRuntime,
    thread_id: str,
    focus: str,
    model: str | ModelSelectionResult,
) -> tuple[str | None, bool, BusyCompaction | None]:
    """Run manual /compact, converting ConcurrentRunError into a typed BusyCompaction."""
    if len(thread_id) == 0:
        return "No active session to compact.", True, None
    choice = ModelSelectionResult(model) if isinstance(model, str) else model
    pending = BusyCompaction(
        thread_id=thread_id,
        focus=focus or None,
        model_override=choice.spec or None,
        fast_mode=choice.fast_mode,
    )
    try:
        summary = await runtime.compact_session(
            thread_id,
            focus=pending.focus,
            model_override=pending.model_override,
            fast_mode=pending.fast_mode,
        )
    except ConcurrentRunError:
        return None, False, pending
    except (ValueError, RuntimeError, OSError) as exc:
        return f"Compaction failed: {exc}", True, None
    return format_compaction_notice(summary), False, None


async def compact_forked_thread(
    runtime: AgentRuntime, thread_id: str, pending: BusyCompaction
) -> tuple[str, bool]:
    """Run deferred compaction on a newly forked child thread preserving user options."""
    try:
        summary = await runtime.compact_session(
            thread_id,
            focus=pending.focus,
            model_override=pending.model_override,
            fast_mode=pending.fast_mode,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        return f"Compaction failed: {exc}", True
    return format_compaction_notice(summary), False
