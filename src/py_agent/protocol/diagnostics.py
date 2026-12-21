"""Prompt-cache and speculative-read diagnostic models for session reporting."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, NonNegativeInt

type CacheDropReason = Literal["likely_expiry", "compaction", "unexplained", "unknown"]


class CacheDrop(BaseModel):
    """Summary of the latest significant prompt-cache drop for one model."""

    model_config = ConfigDict(frozen=True)
    reason: CacheDropReason
    previous_tokens: NonNegativeInt
    reused_tokens: NonNegativeInt


class CacheStats(BaseModel):
    """Aggregate prompt-cache reuse and drop diagnostics for one normalized model identity."""

    model_config = ConfigDict(frozen=True)
    model: str
    reused_tokens: NonNegativeInt | None = None
    last_drop: CacheDrop | None = None


class WorkDiagnostics(BaseModel):
    """Aggregate prompt-cache and speculative-read diagnostics for one execution scope."""

    model_config = ConfigDict(frozen=True)
    scope: Literal["parent", "delegated"]
    cache: tuple[CacheStats, ...] = ()
    claimed: NonNegativeInt = 0
    ready_at_claim: NonNegativeInt = 0
    misses: NonNegativeInt = 0
    evictions: NonNegativeInt = 0
