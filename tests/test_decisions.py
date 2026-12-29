"""Small deterministic cases for the decision functions exercised by mutmut."""

from pathlib import Path

import pytest
from pydantic_ai.messages import (
    CompactionPart,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    repair_messages,
)

from py_agent.config import PySettings, herdr_pane
from py_agent.config.loader import _merge_config_layers
from py_agent.plugins import PluginContext
from py_agent.plugins.builtin.background_compaction import _Prepared
from py_agent.plugins.builtin.permissions import Policy
from py_agent.plugins.workspace_files import _resolve_workspace_file
from py_agent.protocol import (
    LifecycleError,
    TokenTotals,
    TurnPhase,
    TurnState,
    accumulate_usage,
    finish_turn,
    release_steer,
    request_cancel,
    request_steer,
    start_turn,
    switch_session,
)


def test_turn_decisions():
    idle = TurnState("a", completed_turns=2, tokens=TokenTotals(3, 7))
    running = start_turn(idle)
    assert running == TurnState("a", TurnPhase.RUNNING, 2, idle.tokens)
    stopping = request_cancel(running)
    assert stopping == TurnState("a", TurnPhase.CANCELLING, 2, idle.tokens)
    assert switch_session(idle, " a ") == idle
    assert switch_session(idle, " b ") == TurnState("b")
    assert not idle.is_active
    for state in (running, stopping):
        assert state.is_active
        with pytest.raises(
            LifecycleError, match=f"Cannot start a turn while phase is {state.phase}"
        ):
            start_turn(state)
        with pytest.raises(
            LifecycleError, match=f"Cannot switch session while phase is {state.phase}"
        ):
            switch_session(state, "b")
        assert finish_turn(state) == TurnState("a", completed_turns=3, tokens=idle.tokens)
        done = finish_turn(state, input_delta=0, output_delta=2)
        assert done == TurnState("a", completed_turns=3, tokens=TokenTotals(3, 9))
        assert done.tokens.total_tokens == 12
    for state in (idle, stopping):
        with pytest.raises(
            LifecycleError, match=f"Cannot cancel a turn while phase is {state.phase}"
        ):
            request_cancel(state)
    with pytest.raises(LifecycleError, match="Cannot finish a turn while phase is idle"):
        finish_turn(idle)
    with pytest.raises(LifecycleError, match="Session identifier must be non-empty"):
        switch_session(idle, "  ")


def test_steering_decisions():
    idle = TurnState("a", completed_turns=2, tokens=TokenTotals(3, 7))
    running = start_turn(idle)
    first = request_steer(running)
    assert first == TurnState("a", TurnPhase.RUNNING, 2, idle.tokens, 1)
    assert request_steer(first).pending_steers == 2
    assert release_steer(request_steer(first)) == first
    assert release_steer(request_steer(first), together=True) == running
    assert release_steer(first) == running
    assert request_cancel(first) == request_cancel(running)
    assert finish_turn(first) == finish_turn(running)
    for state in (idle, request_cancel(first)):
        with pytest.raises(LifecycleError, match=r"Steering requires a running turn."):
            request_steer(state)
        with pytest.raises(LifecycleError, match=r"No pending steer in a running turn."):
            release_steer(TurnState("a", state.phase, pending_steers=1))
    with pytest.raises(LifecycleError, match=r"No pending steer in a running turn."):
        release_steer(running)


def test_token_deltas():
    assert accumulate_usage(TokenTotals(3, 1), 2, 0) == TokenTotals(5, 1)
    for x, y in [(-1, 0), (0, -1), (-1, -1)]:
        with pytest.raises(LifecycleError, match="Token deltas must be non-negative"):
            accumulate_usage(TokenTotals(3, 1), x, y)
        with pytest.raises(LifecycleError, match="Token counts must be non-negative"):
            TokenTotals(x, y)


def test_workspace_resolution(tmp_path: Path):
    root = tmp_path / "project"
    root.mkdir()
    target = root / "file"
    target.touch()
    (tmp_path / "other").touch()
    (root / "link").symlink_to(tmp_path / "other")
    for token in ("../other", "link", ".", "", "missing", str(target), "../project/file"):
        assert _resolve_workspace_file(root, token) is None
    for token in ("file", "file.", "file)]"):
        assert _resolve_workspace_file(root, token) == (target, "file")
    (root / "x").touch()
    assert _resolve_workspace_file(root, "x!") == (root / "x", "x")
    (root / "file.").touch()
    assert _resolve_workspace_file(root, "file.") == (root / "file.", "file.")


def test_herdr_requires_a_complete_local_pane(monkeypatch: pytest.MonkeyPatch) -> None:
    env = {
        "HERDR_ENV": "1",
        "HERDR_BIN_PATH": "/usr/bin/herdr",
        "HERDR_SOCKET_PATH": "/run/herdr.sock",
        "HERDR_PANE_ID": "w1:p1",
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert herdr_pane() == ("/usr/bin/herdr", "w1:p1")
    for name, value in env.items():
        monkeypatch.delenv(name)
        assert herdr_pane() is None
        monkeypatch.setenv(name, "")
        assert herdr_pane() is None
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("HERDR_BIN_PATH", "herdr")
    assert herdr_pane() is None
    monkeypatch.setenv("HERDR_BIN_PATH", env["HERDR_BIN_PATH"])
    monkeypatch.setenv("HERDR_ENV", "0")
    assert herdr_pane() is None


def test_configuration_precedence():
    for key in ("url", "args", "env", "command"):
        original = {"description": "safe", "allowed_tools": ["read"], "headers": {"a": "b"}}
        defaults = {"mcp_servers": {"m": original}, "plugins": {"p": {"a": 1}}, "model": "a"}
        incoming = {"mcp_servers": {"m": {key: "changed"}}, "plugins": {"p": {"b": 2}}}
        result = _merge_config_layers(defaults, incoming)
        assert result == {
            "mcp_servers": {
                "m": {"description": "safe", "allowed_tools": ["read"], key: "changed"}
            },
            "plugins": {"p": {"a": 1, "b": 2}},
            "model": "a",
        }
        assert "headers" in original
    metadata = {"mcp_servers": {"m": {"description": "new"}}}
    old = {"mcp_servers": {"m": {"url": "location"}}}
    assert _merge_config_layers(old, metadata) == {
        "mcp_servers": {"m": {"description": "new", "url": "location"}}
    }
    assert _merge_config_layers({"plugins": {"p": 1}}, {"plugins": {"p": {"x": 2}}}) == {
        "plugins": {"p": {"x": 2}}
    }
    assert _merge_config_layers({"x": {"a": 1}}, {"x": {"b": 2}}) == {"x": {"b": 2}}
    assert _merge_config_layers({}, {"plugins": {"p": 1}}) == {"plugins": {"p": 1}}


def test_model_override_precedence_across_subscription_aliases():
    defaults = {"service_tier": "fast", "context_window": 120000}
    project = {"context_window": 90000}
    assert _merge_config_layers(
        {"model_overrides": {"chatgpt:one": defaults}},
        {"model_overrides": {"openai-codex:one": project}},
    ) == {"model_overrides": {"openai-codex:one": {"service_tier": "fast", **project}}}


def test_policy_clamps_project_overrides(tmp_path: Path):
    settings = PySettings(workspace=tmp_path, global_permissions={"mode": "auto"})
    config = {
        "mode": "full",
        "max_mode": "read-only",
        "rules": [{"verdict": "allow"}, {"verdict": "deny"}],
        "managed_rules": [{"verdict": "ask"}, {"verdict": "allow"}],
        "protected_paths": ["x"],
        "protected_commands": ["y"],
        "ask_commands": ["z"],
    }
    policy = Policy.resolve(PluginContext(settings, config))
    strict = Policy.resolve(PluginContext(settings, {"mode": "read-only", "max_mode": "auto"}))
    assert strict.mode == "read-only"
    assert strict.max_mode == "auto"
    assert policy.mode == "auto"
    assert policy.effective == "read-only"
    assert policy.protected_paths == ["x"]
    assert policy.protected_commands == ["y"]
    assert policy.ask_commands == [*Policy().ask_commands, "z"]
    assert [r.verdict for r in policy.rules] == ["deny"]
    assert [r.verdict for r in policy.managed_rules] == ["ask"]
    assert Policy.resolve(PluginContext(PySettings(workspace=tmp_path), config)).mode == "full"


def test_compaction_requires_exact_prefix_and_uncompacted_tail():
    first = ModelRequest(parts=[UserPromptPart("first")])
    next_message = ModelRequest(parts=[UserPromptPart("next")])
    part = CompactionPart("short")
    summary = ModelResponse(parts=[part])
    prepared = _Prepared([first], [summary], part, "portable")
    for history in ([], [first], [next_message, first], [first, next_message, summary]):
        assert prepared.splice(list(history)) is None
    result = prepared.splice([first, next_message, first])
    assert result is not None
    assert result.messages == [summary, next_message, first]
    assert result.kept_from == 1
    assert result.part == part
    assert result.handler == "portable"
    assert result.metadata == {"background": True}

    call = ModelResponse(parts=[ToolCallPart("run_code", {"code": "print(77)"}, tool_call_id="c1")])
    stored_part = ToolReturnPart("run_code", {"output": "77\n"}, tool_call_id="c1")
    stored_ret = ModelRequest(parts=[stored_part])
    plain_ret = ModelRequest(
        parts=[
            ToolReturnPart("run_code", "77\n", tool_call_id="c1", timestamp=stored_part.timestamp)
        ]
    )
    cleared = ModelRequest(parts=[CompactionPart("1 earlier tool result was cleared")])
    merged_source = repair_messages([cleared, first, call, stored_ret], repair_last_response=False)
    prepared_merged = _Prepared(merged_source, [summary], part, "native")
    spliced = prepared_merged.splice([cleared, first, call, plain_ret, next_message])
    assert spliced is not None
    assert spliced.messages == [summary, next_message]
    assert spliced.kept_from == 1
    assert prepared_merged.splice([cleared, next_message, call, plain_ret, next_message]) is None
    pending_call = _Prepared([first, call], [summary], part, "native").splice(
        [first, call, plain_ret]
    )
    assert pending_call is not None
    assert pending_call.messages == [summary, plain_ret]
    assert _Prepared([], [summary], part, "native").splice([first, next_message]) is None
