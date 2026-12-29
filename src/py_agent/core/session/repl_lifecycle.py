"""Track local writer lease generations to invalidate stale in-memory REPL state."""

from collections.abc import Callable

from py_agent.core.agent.tools import InMemoryCodeModeReplStore
from py_agent.core.session.writers import ClaimOutcome


class ReplSessionTracker:
    """Detect external writers and crash recoveries that invalidate local REPL state."""

    def __init__(self) -> None:
        self._generations: dict[str, int] = {}

    def observe_claim(
        self,
        outcome: ClaimOutcome,
        repl_store: InMemoryCodeModeReplStore,
    ) -> bool:
        """Advance tracked generation and discard stale REPL state when fenced out."""
        thread_id = outcome.permit.thread_id
        generation = outcome.permit.generation
        previous = self._generations.get(thread_id)
        self._generations[thread_id] = generation
        external_writer = previous is not None and generation != previous + 1
        if outcome.needs_recovery or external_writer:
            repl_store.discard(thread_id)
            return True
        return False

    def on_claim(self, repl_store: InMemoryCodeModeReplStore) -> Callable[[ClaimOutcome], None]:
        """Return a claim callback bound to `repl_store` for `RecoveryContext`."""

        def _handle(outcome: ClaimOutcome) -> None:
            self.observe_claim(outcome, repl_store)

        return _handle

    def discard(self, thread_id: str, repl_store: InMemoryCodeModeReplStore) -> None:
        """Forget both tracked generation and cached REPL state for a deleted thread."""
        self._generations.pop(thread_id, None)
        repl_store.discard(thread_id)

    def clear(self, repl_store: InMemoryCodeModeReplStore) -> None:
        """Reset all tracked generations and clear the associated REPL store."""
        self._generations.clear()
        repl_store.clear()
