"""Tests for Track 2: declarative YAML AgentSpecs, CLI --agent/--agents, and Harness SubAgents."""

import textwrap
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from ag_ui.core import ToolCallArgsEvent, ToolCallResultEvent, ToolCallStartEvent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from py_agent.bootstrap.cli import main as cli_main
from py_agent.config import PySettings
from py_agent.core.agent import (
    apply_agent_spec_to_settings,
    discover_agent_specs,
    load_agent_spec_file,
    resolve_agent_spec,
)
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui.session.commands import SlashCommandRouter
from py_agent.interfaces.tui.tools.card import ToolCallCard
from py_agent.plugins.builtin import builtin_registry
from py_agent.protocol import RunRequest


def _write_yaml(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body).strip() + "\n", encoding="utf-8")
    return path


def test_yaml_agent_discovery_precedence_and_errors(tmp_path: Path) -> None:
    """Project .py/agents overrides global agents by name; invalid YAML errors clearly."""
    global_dir = tmp_path / "global_agents"
    project_ws = tmp_path / "project"
    project_ws.mkdir()

    _write_yaml(
        global_dir / "reviewer.yaml",
        """
        name: reviewer
        description: Global reviewer
        model: openai:gpt-5.4
        instructions: Global review instructions
        metadata:
          read_only: true
          reasoning_effort: high
        """,
    )
    _write_yaml(
        global_dir / "researcher.yaml",
        """
        name: researcher
        description: Global researcher
        instructions: Research the codebase.
        """,
    )
    _write_yaml(
        project_ws / ".py" / "agents" / "reviewer.yaml",
        """
        name: reviewer
        description: Project reviewer override
        model: anthropic:claude-opus-4-7
        instructions: Project-specific review rules.
        metadata:
          read_only: true
          reasoning_effort: medium
        """,
    )

    settings = PySettings(
        project_trusted=True,
        workspace=project_ws,
        agent_dirs=(project_ws / ".py" / "agents", global_dir),
    )
    discovered = discover_agent_specs(settings)
    by_name = {item.name: item for item in discovered}
    assert set(by_name.keys()) == {"reviewer", "researcher"}
    assert by_name["reviewer"].description == "Project reviewer override"
    assert by_name["reviewer"].model == "anthropic:claude-opus-4-7"
    assert by_name["reviewer"].read_only is True
    assert by_name["reviewer"].reasoning_effort == "medium"

    applied = apply_agent_spec_to_settings(settings, by_name["reviewer"])
    assert applied.active_agent == "reviewer"
    assert applied.model == "anthropic:claude-opus-4-7"
    assert applied.reasoning_effort == "medium"
    assert applied.shell_tools == ()
    assert applied.filesystem_tools == ("read_file", "list_files", "grep")

    with pytest.raises(ValueError, match="Unknown agent 'nonexistent'"):
        resolve_agent_spec(settings, "nonexistent")

    broken = _write_yaml(tmp_path / "broken.yaml", "retries: not-an-integer")
    with pytest.raises(ValueError, match=r"Invalid agent spec 'broken\.yaml'"):
        load_agent_spec_file(broken)


def test_cli_agents_flag_readonly_and_unknown_agent_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`py --agents` is read-only and `py --agent <missing>` exits non-zero cleanly."""
    monkeypatch.setenv("HOME", str(tmp_path / "empty_home"))
    clean_ws = tmp_path / "clean_ws"
    clean_ws.mkdir()

    code = cli_main(["--workspace", str(clean_ws), "--agents"])
    assert code == 0
    assert "No YAML agent specs discovered." in capsys.readouterr().out
    assert not (clean_ws / ".py").exists()

    _write_yaml(
        clean_ws / ".py" / "agents" / "auditor.yaml",
        """
        name: auditor
        description: Security auditor
        instructions: Audit security boundaries.
        """,
    )
    code_list = cli_main(["--trust", "--workspace", str(clean_ws), "--agents"])
    assert code_list == 0
    assert "auditor\tSecurity auditor" in capsys.readouterr().out

    code_missing = cli_main(["--workspace", str(clean_ws), "--agent", "does-not-exist"])
    assert code_missing == 1
    assert "Unknown agent 'does-not-exist'" in capsys.readouterr().err


async def test_subagents_delegation_end_to_end_and_tui_card(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LocalRuntime wires Harness SubAgents from .py/agents/*.yaml and delegates cleanly."""
    monkeypatch.setenv("HOME", str(tmp_path / "empty_home"))
    _write_yaml(
        tmp_path / ".py" / "agents" / "reviewer.yaml",
        """
        name: reviewer
        description: Focused read-only reviewer
        instructions: Return a concise review verdict.
        metadata:
          read_only: true
        """,
    )

    def _model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        _ = (messages, info)
        return ModelResponse(parts=[TextPart("Reviewer verdict: LGTM")])

    async def _stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str | DeltaToolCalls]:
        tool_names = [t.name for t in info.function_tools]
        if "load_capability" in tool_names:
            if len(messages) == 1:
                assert "delegate_task" not in tool_names
                yield {
                    0: DeltaToolCall(
                        name="load_capability",
                        json_args='{"id": "sub_agents"}',
                    )
                }
                return
            if "delegate_task" in tool_names and len(messages) == 3:
                yield {
                    0: DeltaToolCall(
                        name="delegate_task",
                        json_args='{"agent_name": "reviewer", "task": "Inspect main.py"}',
                    )
                }
                return
            yield "Parent received reviewer verdict."
            return
        yield "Reviewer verdict: LGTM"

    settings = PySettings(
        project_trusted=True,
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "subagents.db",
        enabled_plugins=("subagents", "skills"),
        reasoning_effort=False,
    )
    runtime = LocalRuntime(settings, model=FunctionModel(_model_fn, stream_function=_stream_fn))

    async with runtime:
        info = runtime.session_info("thread-sub")
        assert "reviewer" in info.available_agents
        assert "delegate_task" not in info.tool_names
        assert "sub_agents" in info.deferred_capabilities

        router = SlashCommandRouter()
        action = await router.dispatch(
            "/agents",
            runtime=runtime,
            current_model=settings.model,
            current_thread_id="thread-sub",
        )
        assert action.notice is not None
        assert "Active agent: py" in action.notice
        assert "reviewer" in action.notice

        events = [
            ev
            async for ev in runtime.run_stream(
                RunRequest(thread_id="thread-sub", prompt="Please review main.py")
            )
        ]

    starts = [ev for ev in events if isinstance(ev, ToolCallStartEvent)]
    delegate_starts = [ev for ev in starts if ev.tool_call_name == "delegate_task"]
    assert len(delegate_starts) == 1
    delegate_id = delegate_starts[0].tool_call_id
    args_events = [
        ev for ev in events if isinstance(ev, ToolCallArgsEvent) and ev.tool_call_id == delegate_id
    ]
    results = [ev for ev in events if isinstance(ev, ToolCallResultEvent)]
    assert any("Reviewer verdict: LGTM" in str(ev.content) for ev in results)

    assert "delegate_task" in runtime.session_info("thread-sub").tool_names
    renderer = builtin_registry(settings).tui_extensions(settings)[0].tool_renderers[0]
    card = ToolCallCard("delegate_task", "tc-sub-1", custom_renderer=renderer.render_header)
    for ev in args_events:
        card.append_args(ev.delta)
    await card.finalize_args()
    rendered_header = str(card._header_view.render())
    assert "subagent reviewer" in rendered_header
    assert "Inspect main.py" in rendered_header

    reviewer_settings = apply_agent_spec_to_settings(
        settings, resolve_agent_spec(settings, "reviewer")
    )
    reviewer_runtime = LocalRuntime(
        reviewer_settings,
        model=FunctionModel(_model_fn, stream_function=_stream_fn),
    )
    async with reviewer_runtime:
        rev_info = reviewer_runtime.session_info("thread-rev")
        assert rev_info.agent_name == "reviewer"
        rev_events = [
            ev
            async for ev in reviewer_runtime.run_stream(
                RunRequest(thread_id="thread-rev", prompt="Review this file")
            )
        ]
    assert len(rev_events) > 0
