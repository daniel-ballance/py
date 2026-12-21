"""Unit tests for prompt-cache reuse, drop attribution, baseline isolation, and privacy."""

from datetime import UTC, datetime, timedelta

from pydantic_ai.messages import (
    CachePoint,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    RequestUsage,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile

from py_agent.core.agent.cache_health import (
    CacheDropRecord,
    CacheHealthTracker,
    expected_cache_retention,
    normalize_model_id,
)


class _StubModel(Model):
    def __init__(
        self,
        *,
        retention: timedelta | None = None,
        profile: ModelProfile | None = None,
        raise_profile: bool = False,
    ) -> None:
        super().__init__(profile=profile)
        self._retention = retention
        self._raise_profile = raise_profile

    @property
    def model_name(self) -> str:
        return "stub-model"

    @property
    def system(self) -> str:
        return "stub"

    @property
    def profile(self) -> ModelProfile:
        if self._raise_profile:
            raise NotImplementedError
        return super().profile

    @profile.setter
    def profile(self, value: ModelProfile) -> None:
        self._profile = value

    def resolve_cache_retention(self, model_settings: object) -> timedelta | None:
        _ = model_settings
        return self._retention

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: object,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        _ = (messages, model_settings, model_request_parameters)
        return ModelResponse(parts=[TextPart("ok")])


class _Clock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, delta: timedelta) -> None:
        self.now += delta


def _ctx(
    model: Model,
    messages: list[ModelMessage] | None = None,
) -> ModelRequestContext:
    return ModelRequestContext(
        model=model,
        messages=messages or [ModelRequest(parts=[UserPromptPart(content="hi")])],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
    )


def _resp(
    read: int = 0,
    write: int = 0,
    *,
    model_name: str | None = "claude-sonnet-4",
    provider_url: str | None = None,
    details: dict[str, int] | None = None,
) -> ModelResponse:
    return ModelResponse(
        parts=[TextPart("ok")],
        usage=RequestUsage(
            input_tokens=read + write + 500,
            output_tokens=100,
            cache_read_tokens=read,
            cache_write_tokens=write,
            details=details or {},
        ),
        provider_name="anthropic",
        model_name=model_name,
        provider_url=provider_url,
    )


def test_normalize_model_id_sanitizes_urls_paths_and_whitespace() -> None:
    assert normalize_model_id("anthropic", "claude-sonnet-4") == "anthropic:claude-sonnet-4"
    assert (
        normalize_model_id("anthropic", "anthropic:claude-sonnet-4") == "anthropic:claude-sonnet-4"
    )
    assert normalize_model_id(None, "gpt-5.4") == "gpt-5.4"
    assert normalize_model_id("https://api.example.com/v1", "gpt-5.4") == "gpt-5.4"
    assert normalize_model_id("anthropic", None) == "unknown"
    assert normalize_model_id("anthropic", "  ") == "unknown"
    assert normalize_model_id("anthropic", "https://evil.example/model") == "unknown"
    assert normalize_model_id("anthropic", "/etc/passwd") == "unknown"
    assert normalize_model_id("anthropic", "../secret") == "unknown"
    assert normalize_model_id("anthropic", "model with spaces") == "unknown"
    assert normalize_model_id("anthropic", "a" * 200) == "unknown"


def test_expected_cache_retention_uses_settings_profile_and_served_cache_points() -> None:
    served_1h: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=["prefix", CachePoint(ttl="1h")])]),
        ModelResponse(parts=[TextPart("ack")]),
        ModelRequest(parts=[UserPromptPart(content="next")]),
    ]
    model_with_default = _StubModel(
        profile=ModelProfile(
            default_cache_retention=timedelta(minutes=5),
            supports_cache=True,
            supported_cache_retentions=("5m", "1h"),
        )
    )
    assert expected_cache_retention(_ctx(model_with_default, served_1h)) == timedelta(hours=1)

    model_ignoring_1h = _StubModel(
        profile=ModelProfile(
            default_cache_retention=timedelta(minutes=5),
            supports_cache=True,
            supported_cache_retentions=("5m",),
        )
    )
    assert expected_cache_retention(_ctx(model_ignoring_1h, served_1h)) == timedelta(minutes=5)

    no_profile_model = _StubModel(raise_profile=True)
    assert expected_cache_retention(_ctx(no_profile_model)) is None

    settings_only = _StubModel(retention=timedelta(minutes=30), raise_profile=True)
    assert expected_cache_retention(_ctx(settings_only, served_1h)) == timedelta(hours=1)


def test_cache_reuse_expiry_unexplained_compaction_and_absent_usage() -> None:
    clock = _Clock(datetime(2026, 4, 1, 12, 0, tzinfo=UTC))
    tracker = CacheHealthTracker(clock=clock)
    model = _StubModel(retention=timedelta(minutes=5))

    s0 = tracker.observe("t1", "parent", "t1", _ctx(model), _resp(read=0, write=8000))
    assert s0.reused_tokens == 0
    assert s0.last_drop is None

    clock.advance(timedelta(minutes=1))
    s1 = tracker.observe("t1", "parent", "t1", _ctx(model), _resp(read=8000, write=1000))
    assert s1.reused_tokens == 8000
    assert s1.last_drop is None

    clock.advance(timedelta(minutes=1))
    s_small = tracker.observe("t1", "parent", "t1", _ctx(model), _resp(read=8800, write=200))
    assert s_small.reused_tokens == 8800
    assert s_small.last_drop is None

    clock.advance(timedelta(minutes=1))
    s_unexplained = tracker.observe("t1", "parent", "t1", _ctx(model), _resp(read=1000, write=8000))
    assert s_unexplained.reused_tokens == 1000
    assert s_unexplained.last_drop is not None
    assert s_unexplained.last_drop.reason == "unexplained"
    assert s_unexplained.last_drop.previous_tokens == 9000
    assert s_unexplained.last_drop.reused_tokens == 1000

    clock.advance(timedelta(minutes=6))
    s_expired = tracker.observe("t1", "parent", "t1", _ctx(model), _resp(read=500, write=7500))
    assert s_expired.last_drop is not None
    assert s_expired.last_drop.reason == "likely_expiry"
    assert s_expired.last_drop.previous_tokens == 9000

    compacted_messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="summary")]),
        ModelResponse(parts=[CompactionPart(content="sum-1", provider_name="anthropic")]),
    ]
    clock.advance(timedelta(minutes=1))
    s_compacted = tracker.observe(
        "t1", "parent", "t1", _ctx(model, compacted_messages), _resp(read=1000, write=7000)
    )
    assert s_compacted.last_drop is not None
    assert s_compacted.last_drop.reason == "compaction"

    tracker.mark_compacted("t1", scope="parent", baseline_id="t1")
    clock.advance(timedelta(minutes=1))
    s_manual_compacted = tracker.observe(
        "t1", "parent", "t1", _ctx(model), _resp(read=500, write=7500)
    )
    assert s_manual_compacted.last_drop is not None
    assert s_manual_compacted.last_drop.reason == "compaction"

    clock.advance(timedelta(minutes=1))
    s_absent_after = tracker.observe("t1", "parent", "t1", _ctx(model), _resp(read=0, write=0))
    assert s_absent_after.reused_tokens is None
    assert s_absent_after.last_drop == CacheDropRecord(
        reason="unknown", previous_tokens=8000, reused_tokens=0
    )

    clock.advance(timedelta(minutes=1))
    s_rebuilt = tracker.observe("t1", "parent", "t1", _ctx(model), _resp(read=3000, write=5000))
    assert s_rebuilt.reused_tokens == 3000
    assert s_rebuilt.last_drop == s_absent_after.last_drop

    no_retention = _StubModel(retention=None, profile=ModelProfile())
    clock.advance(timedelta(minutes=1))
    s_unknown_ret = tracker.observe(
        "t1", "parent", "t1", _ctx(no_retention), _resp(read=1000, write=2000)
    )
    assert s_unknown_ret.last_drop == CacheDropRecord(
        reason="unknown", previous_tokens=8000, reused_tokens=1000
    )


def test_absent_usage_from_start_and_summed_multi_pass_usage() -> None:
    clock = _Clock(datetime(2026, 4, 1, 12, 0, tzinfo=UTC))
    tracker = CacheHealthTracker(clock=clock)
    model = _StubModel(retention=timedelta(minutes=5))

    s_empty = tracker.observe(
        "t_absent", "parent", "t_absent", _ctx(model), _resp(read=0, write=0, model_name="plain")
    )
    assert s_empty.model == "anthropic:plain"
    assert s_empty.reused_tokens is None
    assert s_empty.last_drop is None

    tracker.observe("t_sum", "parent", "t_sum", _ctx(model), _resp(read=0, write=6000))
    clock.advance(timedelta(seconds=30))
    tracker.observe(
        "t_sum",
        "parent",
        "t_sum",
        _ctx(model),
        _resp(read=18000, write=0, details={"message_iterations": 3}),
    )
    clock.advance(timedelta(seconds=30))
    tracker.observe(
        "t_sum",
        "parent",
        "t_sum",
        _ctx(model),
        ModelResponse(
            parts=[
                NativeToolCallPart(tool_name="web_search", args={}, tool_call_id="n1"),
                TextPart("ok"),
            ],
            usage=RequestUsage(input_tokens=18500, output_tokens=100, cache_read_tokens=18000),
            provider_name="anthropic",
            model_name="claude-sonnet-4",
        ),
    )
    clock.advance(timedelta(seconds=30))
    after_sum = tracker.observe(
        "t_sum", "parent", "t_sum", _ctx(model), _resp(read=6000, write=500)
    )
    assert after_sum.last_drop is None


def test_model_switch_session_isolation_delegation_isolation_and_eviction() -> None:
    clock = _Clock(datetime(2026, 4, 1, 12, 0, tzinfo=UTC))
    tracker = CacheHealthTracker(clock=clock, max_threads=2)
    model = _StubModel(retention=timedelta(minutes=5))

    tracker.observe("s1", "parent", "s1", _ctx(model), _resp(read=0, write=8000, model_name="m-a"))
    switched = tracker.observe(
        "s1", "parent", "s1", _ctx(model), _resp(read=0, write=4000, model_name="m-b")
    )
    assert switched.last_drop is None

    back_to_a = tracker.observe(
        "s1", "parent", "s1", _ctx(model), _resp(read=1000, write=5000, model_name="m-a")
    )
    assert back_to_a.last_drop is not None
    assert back_to_a.last_drop.reason == "unexplained"

    other_session = tracker.observe(
        "s2", "parent", "s2", _ctx(model), _resp(read=0, write=4000, model_name="m-a")
    )
    assert other_session.last_drop is None

    child_1 = tracker.observe(
        "s1",
        "delegated",
        "child-1",
        _ctx(model),
        _resp(read=0, write=9000, model_name="m-a", provider_url="https://api.example.com/a"),
    )
    child_2 = tracker.observe(
        "s1",
        "delegated",
        "child-2",
        _ctx(model),
        _resp(read=0, write=3000, model_name="m-a", provider_url="https://api.example.com/b"),
    )
    assert child_1.last_drop is None
    assert child_2.last_drop is None
    assert "api.example.com" not in str(tracker.snapshot("s1", "delegated"))

    tracker.mark_compacted("missing")
    tracker.mark_compacted("s1", scope="delegated", baseline_id="child-1")
    tracker.observe("s3", "parent", "s3", _ctx(TestModel()), _resp(read=0, write=5000))
    assert tracker.snapshot("s2", "parent") == ()
    tracker.discard("s3")
    assert tracker.snapshot("s3", "parent") == ()


def test_unmeasured_usage_encrypted_compaction_fallback_model_and_thresholds() -> None:
    clock = _Clock(datetime(2026, 4, 1, 12, 0, tzinfo=UTC))
    tracker = CacheHealthTracker(clock=clock)
    model = _StubModel(retention=timedelta(minutes=5))

    fallback_resp = ModelResponse(
        parts=[TextPart("ok")],
        usage=RequestUsage(input_tokens=40_000, cache_write_tokens=40_000),
        provider_name=None,
        model_name=None,
    )
    init = tracker.observe("t-edge", "parent", "t-edge", _ctx(model), fallback_resp)
    assert init.model == "stub:stub-model"
    assert init.last_drop is None

    unmeasured = ModelResponse(
        parts=[TextPart("ok")],
        usage=RequestUsage(unmeasured_requests=1),
        provider_name=None,
        model_name=None,
    )
    after_unmeasured = tracker.observe("t-edge", "parent", "t-edge", _ctx(model), unmeasured)
    assert after_unmeasured.reused_tokens is None
    assert after_unmeasured.last_drop is None

    clock.advance(timedelta(minutes=5))
    exact_ratio = ModelResponse(
        parts=[TextPart("ok")],
        usage=RequestUsage(input_tokens=40_000, cache_read_tokens=38_000, cache_write_tokens=2_000),
        provider_name=None,
        model_name=None,
    )
    assert tracker.observe("t-edge", "parent", "t-edge", _ctx(model), exact_ratio).last_drop is None

    clock.advance(timedelta(minutes=5))
    at_ttl = ModelResponse(
        parts=[TextPart("ok")],
        usage=RequestUsage(
            input_tokens=40_000, cache_read_tokens=30_000, cache_write_tokens=10_000
        ),
        provider_name=None,
        model_name=None,
    )
    at_ttl_stat = tracker.observe("t-edge", "parent", "t-edge", _ctx(model), at_ttl)
    assert at_ttl_stat.last_drop is not None
    assert at_ttl_stat.last_drop.reason == "unexplained"

    enc_1: list[ModelMessage] = [
        ModelResponse(parts=[CompactionPart(provider_name="stub", encrypted_content="blob-1")])
    ]
    enc_2: list[ModelMessage] = [
        ModelResponse(parts=[CompactionPart(provider_name="stub", encrypted_content="blob-2")])
    ]
    tracker.observe("t-enc", "parent", "t-enc", _ctx(model, enc_1), _resp(read=0, write=10_000))
    clock.advance(timedelta(seconds=30))
    replaced = tracker.observe(
        "t-enc", "parent", "t-enc", _ctx(model, enc_2), _resp(read=1_000, write=4_000)
    )
    assert replaced.last_drop is not None
    assert replaced.last_drop.reason == "compaction"


def test_read_only_provider_zero_drops_distinguish_compaction_expiry_and_avoid_duplicates() -> None:
    clock = _Clock(datetime(2026, 4, 1, 12, 0, tzinfo=UTC))
    tracker = CacheHealthTracker(clock=clock)
    openai_model = _StubModel(retention=timedelta(minutes=5))
    gemini_model = _StubModel(retention=None, profile=ModelProfile())

    def _ro(read: int, *, provider: str = "openai", model_name: str = "gpt-5.4") -> ModelResponse:
        return ModelResponse(
            parts=[TextPart("ok")],
            usage=RequestUsage(input_tokens=read + 500, output_tokens=100, cache_read_tokens=read),
            provider_name=provider,
            model_name=model_name,
        )

    assert (
        tracker.observe("ro-c", "parent", "ro-c", _ctx(openai_model), _ro(10_000)).last_drop is None
    )
    tracker.mark_compacted("ro-c", scope="parent", baseline_id="ro-c")
    clock.advance(timedelta(minutes=1))
    compacted_zero = tracker.observe("ro-c", "parent", "ro-c", _ctx(openai_model), _ro(0))
    assert compacted_zero.reused_tokens is None
    assert compacted_zero.last_drop == CacheDropRecord(
        reason="compaction", previous_tokens=10_000, reused_tokens=0
    )
    clock.advance(timedelta(minutes=1))
    after_compact = tracker.observe("ro-c", "parent", "ro-c", _ctx(openai_model), _ro(3_000))
    assert after_compact.reused_tokens == 3_000
    assert after_compact.last_drop == compacted_zero.last_drop

    assert (
        tracker.observe("ro-e", "parent", "ro-e", _ctx(openai_model), _ro(10_000)).last_drop is None
    )
    clock.advance(timedelta(hours=1))
    expired_zero = tracker.observe("ro-e", "parent", "ro-e", _ctx(openai_model), _ro(0))
    assert expired_zero.reused_tokens is None
    assert expired_zero.last_drop == CacheDropRecord(
        reason="likely_expiry", previous_tokens=10_000, reused_tokens=0
    )
    clock.advance(timedelta(minutes=1))
    after_expiry = tracker.observe("ro-e", "parent", "ro-e", _ctx(openai_model), _ro(2_500))
    assert after_expiry.reused_tokens == 2_500
    assert after_expiry.last_drop == expired_zero.last_drop

    clock.advance(timedelta(minutes=1))
    in_ttl_zero = tracker.observe("ro-e", "parent", "ro-e", _ctx(openai_model), _ro(0))
    assert in_ttl_zero.last_drop == CacheDropRecord(
        reason="unknown", previous_tokens=2_500, reused_tokens=0
    )
    clock.advance(timedelta(minutes=1))
    still_cold = tracker.observe("ro-e", "parent", "ro-e", _ctx(openai_model), _ro(0))
    assert still_cold.last_drop == in_ttl_zero.last_drop
    clock.advance(timedelta(minutes=1))
    rebuilding = tracker.observe("ro-e", "parent", "ro-e", _ctx(openai_model), _ro(1_000))
    assert rebuilding.last_drop == in_ttl_zero.last_drop

    gem_init = tracker.observe(
        "ro-g",
        "parent",
        "ro-g",
        _ctx(gemini_model),
        _ro(10_000, provider="google", model_name="gemini-2.5-pro"),
    )
    assert gem_init.last_drop is None
    clock.advance(timedelta(hours=1))
    gem_zero = tracker.observe(
        "ro-g",
        "parent",
        "ro-g",
        _ctx(gemini_model),
        _ro(0, provider="google", model_name="gemini-2.5-pro"),
    )
    assert gem_zero.last_drop == CacheDropRecord(
        reason="unknown", previous_tokens=10_000, reused_tokens=0
    )
    clock.advance(timedelta(minutes=1))
    gem_rebuild = tracker.observe(
        "ro-g",
        "parent",
        "ro-g",
        _ctx(gemini_model),
        _ro(4_000, provider="google", model_name="gemini-2.5-pro"),
    )
    assert gem_rebuild.last_drop == gem_zero.last_drop
    compacted_msgs: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="summary")]),
        ModelResponse(parts=[CompactionPart(content="s", provider_name="google")]),
    ]
    clock.advance(timedelta(minutes=1))
    gem_compacted = tracker.observe(
        "ro-g",
        "parent",
        "ro-g",
        _ctx(gemini_model, compacted_msgs),
        _ro(0, provider="google", model_name="gemini-2.5-pro"),
    )
    assert gem_compacted.last_drop == CacheDropRecord(
        reason="compaction", previous_tokens=4_000, reused_tokens=0
    )
