"""Speculatively summarize settled history without writing to the conversation store."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
lazy from pydantic_ai.capabilities import AbstractCapability

from py_agent.plugins.contracts import PluginContext, PyPlugin
lazy from py_agent.plugins.builtin.background_compaction_runner import (
    BackgroundCompaction,
    _Prepared,
)


class BackgroundOptions(BaseModel):
    """Thresholds are percentages of the serving model's context window."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    clear_at: int = Field(default=75, gt=0)
    prepare_at: int = 80
    compact_at: int = Field(default=90, lt=100)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if not self.clear_at < self.prepare_at < self.compact_at:
            msg = "Expected 0 < clear_at < prepare_at < compact_at < 100."
            raise ValueError(msg)
        return self


class BackgroundCompactionPlugin(PyPlugin):
    name = "background_compaction"
    description = "Prepare native or portable summaries during a run and between turns."

    def build(self, ctx: PluginContext, strategy: AbstractCapability[None]) -> BackgroundCompaction:
        return BackgroundCompaction(BackgroundOptions.model_validate(ctx.config), strategy)


__all__ = ["BackgroundCompaction", "BackgroundCompactionPlugin", "BackgroundOptions", "_Prepared"]
