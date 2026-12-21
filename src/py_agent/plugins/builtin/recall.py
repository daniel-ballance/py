"""Recover exact details from one conversation, including results omitted by Code Mode."""

lazy from pydantic_ai.capabilities import AbstractCapability
lazy from pydantic_ai_harness.step_persistence import StepStore

from py_agent.plugins.contracts import PyPlugin
lazy from py_agent.plugins.builtin.recall_capability import (
    BriefConversationSearch,
    PublicHistory,
    PublicSnapshots,
    PublicWorkLog,
    RecallInstructions,
    RecordingWorkLog,
    WorkLogReader,
    build_recall_capabilities,
)
lazy from py_agent.plugins.builtin.recall_store import Log

RECALL_ID = "recall"
RECALL_DESCRIPTION = (
    "Search this conversation's earlier messages and tool results, including details a "
    "summary dropped. Load it before saying something was not provided."
)
SEARCH_DESCRIPTION = (
    "Search the persisted history of this conversation, including earlier messages that "
    "compaction dropped from the live context. Results are ordered by relevance. A result "
    "may name the run it came from: pass `run_id` to search only that run, such as the full "
    "transcript a compaction receipt references."
)


class RecallPlugin(PyPlugin):
    name = "recall"
    description = "Search earlier messages and tool results in this session."

    def build(self, store: StepStore, log: Log) -> list[AbstractCapability[None]]:
        return build_recall_capabilities(store, log)


__all__ = [
    "RECALL_DESCRIPTION",
    "RECALL_ID",
    "SEARCH_DESCRIPTION",
    "BriefConversationSearch",
    "PublicHistory",
    "PublicSnapshots",
    "PublicWorkLog",
    "RecallInstructions",
    "RecallPlugin",
    "RecordingWorkLog",
    "WorkLogReader",
]
