"""Prompt-cache reuse and collapse detection using public Pydantic AI APIs."""

import hashlib
import json
import re
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic_ai.messages import (
    CachePoint,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext

type DropReason = Literal["likely_expiry", "compaction", "unexplained", "unknown"]
type _Scope = Literal["parent", "delegated"]
type _BaselineKey = tuple[_Scope, str, str, str]

MIN_MISSED_RATIO = 0.05
MIN_MISSED_TOKENS = 2000
MAX_TRACKED_THREADS = 256
MAX_MODEL_ID_CHARS = 128

_CACHE_POINT_TTLS: dict[str, timedelta] = {"5m": timedelta(minutes=5), "1h": timedelta(hours=1)}
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._:/-]+$")


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _sanitize_identity_token(raw: str | None) -> str | None:
    if raw is None:
        return None
    token = raw.strip()
    invalid = (
        len(token) == 0
        or len(token) > MAX_MODEL_ID_CHARS
        or "://" in token
        or ".." in token
        or token.startswith("/")
        or token.endswith("/")
        or _SAFE_TOKEN_RE.fullmatch(token) is None
    )
    return None if invalid else token


def normalize_model_id(provider_name: str | None, model_name: str | None) -> str:
    """Return a sanitized provider/model identifier without URLs, paths, or whitespace."""
    model = _sanitize_identity_token(model_name)
    if model is None:
        return "unknown"
    provider = _sanitize_identity_token(provider_name)
    if provider is not None and not model.startswith(f"{provider}:"):
        return f"{provider}:{model}"
    return model


def _response_model_label(request_context: ModelRequestContext, response: ModelResponse) -> str:
    provider_name = (
        response.provider_name
        if response.provider_name is not None
        else (request_context.model.system if response.model_name is None else None)
    )
    model_name = (
        response.model_name if response.model_name is not None else request_context.model.model_name
    )
    return normalize_model_id(provider_name, model_name)


def _url_fingerprint(provider_url: str | None) -> str:
    if provider_url is None or len(provider_url) == 0:
        return ""
    return hashlib.sha256(provider_url.encode("utf-8")).hexdigest()[:16]


def _compaction_state(
    messages: Sequence[ModelMessage], response: ModelResponse
) -> tuple[int, str | None]:
    parts = [
        part
        for message in (*messages, response)
        for part in message.parts
        if isinstance(part, CompactionPart)
    ]
    if len(parts) == 0:
        return 0, None
    latest = parts[-1]
    payload = json.dumps(
        [
            latest.content,
            latest.encrypted_content,
            latest.id,
            latest.provider_name,
            latest.provider_details,
            latest.metadata,
        ],
        sort_keys=True,
        default=str,
    )
    return len(parts), hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sums_cache_usage(response: ModelResponse) -> bool:
    details = response.usage.details
    passes = details.get("message_iterations")
    if passes is not None:
        return passes + details.get("compaction_iterations", 0) > 1
    return "tool_use_prompt_tokens" not in details and any(
        isinstance(part, NativeToolCallPart) for part in response.parts
    )


def _max_served_cache_point_ttl(
    messages: Sequence[ModelMessage], *, honored: Sequence[str] | None
) -> timedelta | None:
    served = next(
        (i for i in range(len(messages), 0, -1) if isinstance(messages[i - 1], ModelResponse)),
        0,
    )
    ttls = [
        _CACHE_POINT_TTLS[item.ttl]
        for message in messages[:served]
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and not isinstance(part.content, str)
        for item in part.content
        if isinstance(item, CachePoint)
        and item.ttl in _CACHE_POINT_TTLS
        and (honored is None or item.ttl in honored)
    ]
    return max(ttls) if len(ttls) > 0 else None


def expected_cache_retention(request_context: ModelRequestContext) -> timedelta | None:
    """Resolve the provider prompt-cache retention window using public model APIs."""
    model = request_context.model
    retention = model.resolve_cache_retention(request_context.model_settings)
    try:
        profile = model.profile
    except NotImplementedError:
        profile = None
    if retention is None and profile is not None:
        retention = profile.get("default_cache_retention")
    if retention is None:
        return None
    honored = (
        profile.get("supported_cache_retentions", ())
        if profile is not None and profile.get("supports_cache", False)
        else None
    )
    point_ttl = _max_served_cache_point_ttl(request_context.messages, honored=honored)
    return max(retention, point_ttl) if point_ttl is not None else retention


@dataclass(frozen=True, slots=True)
class CacheDropRecord:
    """Internal snapshot of a significant prompt-cache drop."""

    reason: DropReason
    previous_tokens: int
    reused_tokens: int


@dataclass(frozen=True, slots=True)
class CacheStatsRecord:
    """Internal snapshot of prompt-cache reuse and drop status for one model."""

    model: str
    reused_tokens: int | None = None
    last_drop: CacheDropRecord | None = None


@dataclass(frozen=True, slots=True)
class _CacheMark:
    established_tokens: int
    last_seen: datetime
    compactions: int = 0
    latest_compaction: str | None = None
    compacted_since: bool = False


@dataclass(frozen=True, slots=True)
class _Observation:
    request_context: ModelRequestContext
    response: ModelResponse
    now: datetime
    unreported: bool
    compactions: int
    latest_compaction: str | None


@dataclass(slots=True)
class _ThreadCacheState:
    marks: dict[_BaselineKey, _CacheMark]
    stats: dict[_Scope, dict[str, CacheStatsRecord]]


def _classify_drop(mark: _CacheMark, obs: _Observation) -> DropReason:
    compacted = (
        mark.compacted_since
        or obs.compactions > mark.compactions
        or obs.latest_compaction not in (None, mark.latest_compaction)
    )
    if compacted:
        return "compaction"
    retention = expected_cache_retention(obs.request_context)
    if retention is not None and (obs.now - mark.last_seen) > retention:
        return "likely_expiry"
    if obs.unreported or retention is None:
        return "unknown"
    return "unexplained"


class CacheHealthTracker:
    """Track per-session, per-scope, per-model prompt-cache baselines and drops."""

    def __init__(
        self,
        *,
        clock: Callable[[], datetime] = _utc_now,
        min_missed_ratio: float = MIN_MISSED_RATIO,
        min_missed_tokens: int = MIN_MISSED_TOKENS,
        max_threads: int = MAX_TRACKED_THREADS,
    ) -> None:
        self._clock = clock
        self._min_missed_ratio = min_missed_ratio
        self._min_missed_tokens = min_missed_tokens
        self._max_threads = max_threads
        self._threads: OrderedDict[str, _ThreadCacheState] = OrderedDict()

    def _thread(self, thread_id: str) -> _ThreadCacheState:
        state = self._threads.get(thread_id)
        if state is None:
            state = _ThreadCacheState(marks={}, stats={"parent": {}, "delegated": {}})
            self._threads[thread_id] = state
        self._threads.move_to_end(thread_id)
        while len(self._threads) > self._max_threads:
            self._threads.popitem(last=False)
        return state

    def observe(
        self,
        thread_id: str,
        scope: _Scope,
        baseline_id: str,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> CacheStatsRecord:
        """Judge a response against its isolated baseline and update aggregate model stats."""
        state = self._thread(thread_id)
        model_label = _response_model_label(request_context, response)
        url_digest = _url_fingerprint(response.provider_url)
        key: _BaselineKey = (scope, baseline_id, model_label, url_digest)
        mark = state.marks.get(key)
        established = mark.established_tokens if mark is not None else 0
        previous_stat = state.stats[scope].get(model_label)
        prior_drop = previous_stat.last_drop if previous_stat is not None else None
        read, write = response.usage.cache_read_tokens, response.usage.cache_write_tokens
        unreported = read == 0 and write == 0
        if response.usage.unmeasured_requests > 0 or (unreported and established == 0):
            record = CacheStatsRecord(model=model_label, reused_tokens=None, last_drop=prior_drop)
            state.stats[scope][model_label] = record
            return record
        compactions, latest_compaction = _compaction_state(request_context.messages, response)
        obs = _Observation(
            request_context=request_context,
            response=response,
            now=self._clock(),
            unreported=unreported,
            compactions=compactions,
            latest_compaction=latest_compaction,
        )
        drop = self._detect_drop(mark, obs)
        if not unreported or drop is not None:
            self._advance_mark(state.marks, key, mark, obs, has_drop=drop is not None)
        record = CacheStatsRecord(
            model=model_label,
            reused_tokens=None if unreported else read,
            last_drop=drop if drop is not None else prior_drop,
        )
        state.stats[scope][model_label] = record
        return record

    def _detect_drop(self, mark: _CacheMark | None, obs: _Observation) -> CacheDropRecord | None:
        if mark is None:
            return None
        read = obs.response.usage.cache_read_tokens
        established = mark.established_tokens
        missed = established - read
        if missed < self._min_missed_tokens or missed <= established * self._min_missed_ratio:
            return None
        reason = _classify_drop(mark, obs)
        return CacheDropRecord(reason=reason, previous_tokens=established, reused_tokens=read)

    def _advance_mark(
        self,
        marks: dict[_BaselineKey, _CacheMark],
        key: _BaselineKey,
        mark: _CacheMark | None,
        obs: _Observation,
        *,
        has_drop: bool,
    ) -> None:
        read = obs.response.usage.cache_read_tokens
        write = obs.response.usage.cache_write_tokens
        established = mark.established_tokens if mark is not None else 0
        if _sums_cache_usage(obs.response):
            if mark is not None:
                marks[key] = replace(mark, last_seen=obs.now, compacted_since=False)
            return
        updated = (read + write) if has_drop else max(established, read + write)
        marks[key] = _CacheMark(
            established_tokens=updated,
            last_seen=obs.now,
            compactions=obs.compactions,
            latest_compaction=obs.latest_compaction,
            compacted_since=False,
        )

    def mark_compacted(
        self, thread_id: str, scope: _Scope = "parent", baseline_id: str | None = None
    ) -> None:
        """Flag existing baselines in a thread/scope as compacted before the next request."""
        state = self._threads.get(thread_id)
        if state is None:
            return
        for key, mark in list(state.marks.items()):
            key_scope, key_baseline, _, _ = key
            if key_scope == scope and (baseline_id is None or key_baseline == baseline_id):
                state.marks[key] = replace(mark, compacted_since=True)

    def snapshot(self, thread_id: str, scope: _Scope) -> tuple[CacheStatsRecord, ...]:
        """Return ordered aggregate cache stats for one session thread and scope."""
        state = self._threads.get(thread_id)
        return () if state is None else tuple(state.stats[scope].values())

    def discard(self, thread_id: str) -> None:
        """Remove all cache baselines and stats for a deleted thread."""
        self._threads.pop(thread_id, None)
