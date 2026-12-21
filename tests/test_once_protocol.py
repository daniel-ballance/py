"""Protocol validation and AG-UI wire round-trip tests for one-prompt turn controls."""

import json
from collections.abc import Mapping

import pytest
from pydantic import ValidationError

from py_agent.interfaces.http.client import _forwarded_props
from py_agent.interfaces.http.server import parse_agent_payload
from py_agent.protocol import RunRequest, SteerRequest


def _ag_ui_payload(
    *,
    prompt: str = "Explain this diff",
    forwarded_props: Mapping[str, object] | None = None,
) -> bytes:
    body: dict[str, object] = {
        "threadId": "thread-1",
        "runId": "run-1",
        "state": {},
        "messages": [{"id": "u-1", "role": "user", "content": prompt}],
        "tools": [],
        "context": [],
        "forwardedProps": forwarded_props if forwarded_props is not None else {},
    }
    return json.dumps(body).encode("utf-8")


@pytest.mark.parametrize(
    "effort",
    [None, False, "minimal", "low", "medium", "high", "xhigh", "max"],
)
def test_run_request_accepts_valid_reasoning_levels(effort: object) -> None:
    req = RunRequest.model_validate(
        {"thread_id": "t1", "prompt": "hello", "reasoning_effort": effort}
    )
    assert req.reasoning_effort is effort


@pytest.mark.parametrize("bad_effort", [0, 1, True, 1.5, "off", "bogus", "", []])
def test_run_request_rejects_invalid_reasoning_effort(bad_effort: object) -> None:
    with pytest.raises(ValidationError):
        RunRequest.model_validate(
            {"thread_id": "t1", "prompt": "hello", "reasoning_effort": bad_effort}
        )


@pytest.mark.parametrize("bad_override", ["", "   ", 123, True, []])
def test_run_request_rejects_invalid_model_override(bad_override: object) -> None:
    with pytest.raises(ValidationError):
        RunRequest.model_validate(
            {"thread_id": "t1", "prompt": "hello", "model_override": bad_override}
        )


@pytest.mark.parametrize("bad_fast", [0, 1, "true", []])
def test_run_request_rejects_non_bool_fast_mode(bad_fast: object) -> None:
    with pytest.raises(ValidationError):
        RunRequest.model_validate({"thread_id": "t1", "prompt": "hello", "fast_mode": bad_fast})


@pytest.mark.parametrize("bad_window", [0, -1, True, False, 64000.0, "64000"])
def test_run_request_rejects_invalid_context_window(bad_window: object) -> None:
    with pytest.raises(ValidationError):
        RunRequest.model_validate(
            {"thread_id": "t1", "prompt": "hello", "context_window": bad_window}
        )


def test_run_request_strips_model_override_and_accepts_positive_window() -> None:
    req = RunRequest(
        thread_id="t1",
        prompt="hello",
        model_override="  openai:gpt-5  ",
        fast_mode=False,
        reasoning_effort=False,
        context_window=64000,
    )
    assert req.model_override == "openai:gpt-5"
    assert req.fast_mode is False
    assert req.reasoning_effort is False
    assert req.context_window == 64000


def test_forwarded_props_and_parse_agent_payload_round_trip() -> None:
    original = RunRequest(
        thread_id="thread-1",
        run_id="run-1",
        prompt="Review this",
        user_message_id="u-1",
        interactive=True,
        file_references=("src/app.py",),
        model_override="probe:review",
        fast_mode=True,
        reasoning_effort="high",
        context_window=96000,
    )
    forwarded = _forwarded_props(original)
    assert forwarded == {
        "interactive": True,
        "fileReferences": ["src/app.py"],
        "modelOverride": "probe:review",
        "fastMode": True,
        "reasoningEffort": "high",
        "contextWindow": 96000,
    }
    parsed = parse_agent_payload(_ag_ui_payload(prompt="Review this", forwarded_props=forwarded))
    assert parsed.model_override == "probe:review"
    assert parsed.fast_mode is True
    assert parsed.reasoning_effort == "high"
    assert parsed.context_window == 96000
    assert parsed.interactive is True
    assert parsed.file_references == ("src/app.py",)


def test_false_effort_and_false_fast_mode_round_trip() -> None:
    original = RunRequest(
        thread_id="thread-1",
        prompt="No thinking",
        fast_mode=False,
        reasoning_effort=False,
    )
    forwarded = _forwarded_props(original)
    assert forwarded["fastMode"] is False
    assert forwarded["reasoningEffort"] == "off"
    assert "contextWindow" not in forwarded
    parsed = parse_agent_payload(_ag_ui_payload(prompt="No thinking", forwarded_props=forwarded))
    assert parsed.fast_mode is False
    assert parsed.reasoning_effort is False
    assert parsed.context_window is None

    direct_false = parse_agent_payload(_ag_ui_payload(forwarded_props={"reasoningEffort": False}))
    assert direct_false.reasoning_effort is False


@pytest.mark.parametrize(
    ("forwarded", "match"),
    [
        ({"modelOverride": ""}, "modelOverride"),
        ({"modelOverride": "   "}, "modelOverride"),
        ({"modelOverride": 123}, "modelOverride"),
        ({"modelOverride": True}, "modelOverride"),
        ({"modelOverride": ["a"]}, "modelOverride"),
        ({"modelOverride": {"a": 1}}, "modelOverride"),
        ({"fastMode": "true"}, "fastMode"),
        ({"fastMode": 1}, "fastMode"),
        ({"fastMode": 0}, "fastMode"),
        ({"reasoningEffort": True}, "reasoningEffort"),
        ({"reasoningEffort": 0}, "reasoningEffort"),
        ({"reasoningEffort": 1}, "reasoningEffort"),
        ({"reasoningEffort": 1.5}, "reasoningEffort"),
        ({"reasoningEffort": "bogus"}, "reasoningEffort"),
        ({"reasoningEffort": ""}, "reasoningEffort"),
        ({"reasoningEffort": []}, "reasoningEffort"),
        ({"contextWindow": 0}, "contextWindow"),
        ({"contextWindow": -10}, "contextWindow"),
        ({"contextWindow": True}, "contextWindow"),
        ({"contextWindow": False}, "contextWindow"),
        ({"contextWindow": 64000.5}, "contextWindow"),
        ({"contextWindow": "64000"}, "contextWindow"),
    ],
)
def test_parse_agent_payload_rejects_malformed_forwarded_props(
    forwarded: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        parse_agent_payload(_ag_ui_payload(forwarded_props=forwarded))


@pytest.mark.parametrize(
    "extra",
    [
        {"model_override": "probe:review"},
        {"reasoning_effort": "high"},
        {"fast_mode": True},
        {"context_window": 64000},
    ],
)
def test_steer_request_rejects_turn_controls(extra: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SteerRequest.model_validate({"id": "s-1", "prompt": "keep going", **extra})


def test_literal_prompt_content_survives_protocol_and_wire_round_trip() -> None:
    literal = (
        "Line 1: $HOME ${MODEL} $(uname -a)\n"
        "```python\n"
        "def f(): return '[bold red]<tag>&amp;</tag>[/bold red]'\n"
        "```"
    )
    req = RunRequest(
        thread_id="thread-1",
        prompt=literal,
        model_override="probe:review",
        reasoning_effort="low",
    )
    parsed = parse_agent_payload(
        _ag_ui_payload(prompt=req.prompt, forwarded_props=_forwarded_props(req))
    )
    assert parsed.prompt == literal
