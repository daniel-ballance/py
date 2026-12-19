"""Session hooks for plugin state that travels with conversation checkpoints."""

from dataclasses import dataclass
from typing import Self

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import CapabilityEvent, ModelMessage, ToolReturnPart

from py_agent.protocol import ACTIVITY_PANEL_CHANGE, PanelChange


@dataclass(kw_only=True)
class PanelChangeEvent(CapabilityEvent, namespace="py_panel"):
    """An expandable transcript entry for the tool call that changed a panel."""

    outer_call_id: str
    change: PanelChange

    @classmethod
    def record(cls, part: ToolReturnPart, change: PanelChange) -> Self:
        """Attach the same change to a persisted result and its live activity."""
        part.metadata = {
            **(part.metadata if isinstance(part.metadata, dict) else {}),
            ACTIVITY_PANEL_CHANGE: change.model_dump(mode="json"),
        }
        return cls(outer_call_id=part.tool_call_id, change=change)


class SessionExtension(AbstractCapability[None]):
    """Agent hooks and stateless callbacks shared by live and idle operations."""

    async def close(self) -> None:
        """Drain runtime-owned work before releasing models or switching plugins."""

    async def delete_session(self, thread_id: str) -> None:
        """Release state belonging to a deleted conversation."""

    async def fork_session(
        self, source: str, target: str, messages: list[ModelMessage], *, current: bool
    ) -> None:
        """Initialize the child from the selected checkpoint before publishing the fork."""

    async def after_compaction(
        self, thread: str, messages: list[ModelMessage], kept_from: int
    ) -> int:
        """Restore plugin context before the unchanged tail and return its new start index."""
        _ = thread, messages
        return kept_from
