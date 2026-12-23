"""Exercise the AG-UI boundary used by both ACP versions."""

from types import SimpleNamespace

import pytest
from acp import RequestError
from acp.experimental.v2 import schema as acp
from ag_ui.core import (
    ActivitySnapshotEvent,
    AssistantMessage,
    FunctionCall,
    MessagesSnapshotEvent,
    ReasoningMessage,
    ReasoningMessageContentEvent,
    ReasoningMessageEndEvent,
    TextMessageEndEvent,
    TextPart,
    ToolCall,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
    ToolMessage,
)
from pydantic_ai import BinaryContent
from pydantic_ai.messages import UserPromptPart

from py_agent.config import PySettings
from py_agent.core.session.agui import PyAGUIAdapter, build_run_input
from py_agent.core.session.reload import _catalog_entry
from py_agent.interfaces.acp.config import Controls
from py_agent.interfaces.acp.content import make_request, mcp_configs
from py_agent.interfaces.acp.events import Projection
from py_agent.interfaces.acp.names import model_name
from py_agent.interfaces.http.server import parse_agent_payload
from py_agent.protocol import (
    ACTIVITY_CODE_MODE_TOOL,
    ACTIVITY_CONTEXT_USAGE,
    ACTIVITY_PANEL_CHANGE,
    ModelCatalogEntry,
    SessionInfo,
)
from py_agent.providers import CatalogModel, discover_model_catalog
from py_agent.providers.metadata import DiscoveredModel


@pytest.fixture
def controls(tmp_path):
    info = SessionInfo(thread_id="id", workspace=str(tmp_path), model="sample:a", skills_count=0)
    model = ModelCatalogEntry(spec="sample:a", provider="sample", model_id="a", fast_supported=True)
    other = ModelCatalogEntry(
        spec="sample:b", provider="sample", model_id="b", reasoning_levels=["high"]
    )
    return Controls(info, {model.spec: model, other.spec: other}, model.spec, "low")


_NATIVE_MODEL_NAMES = (
    ("chatgpt:gpt-5.3-codex-spark", "GPT-5.3 Codex Spark", "ChatGPT · GPT-5.3 Codex Spark"),
    ("claude:claude-opus-5-6", "Claude Opus 5.6", "Claude · Claude Opus 5.6"),
    ("claude:claude-sonnet-5-6", "Claude Sonnet 5.6", "Claude · Claude Sonnet 5.6"),
    ("anthropic:claude-sonnet-5-6", "Claude Sonnet 5.6", "Anthropic API · Claude Sonnet 5.6"),
    ("claude:claude-haiku-4-5-20251001", "Claude Haiku 4.5", "Claude · Claude Haiku 4.5"),
    ("google-ai:claude-opus-5-5", "Claude Opus 5.5", "Google AI · Claude Opus 5.5"),
    ("google-ai:gemini-3.8-flash", "Gemini 3.8 Flash", "Google AI · Gemini 3.8 Flash"),
    ("google-ai:gpt-oss-120b", "GPT-OSS 120B", "Google AI · GPT-OSS 120B"),
    ("x@work:grok-4.6", "Grok 4.6 (work)", "X · Grok 4.6 (work)"),
    (
        "x:grok-4.20-0309-non-reasoning",
        "Grok 4.20 Non-Reasoning",
        "X · Grok 4.20 Non-Reasoning",
    ),
    ("anthropic:claude-sonnet-5-5", "Claude Sonnet 5.5", "Anthropic API · Claude Sonnet 5.5"),
    ("test", "test", "test"),
)


def test_model_names_read_like_native_providers():
    for spec, scoped, unscoped in _NATIVE_MODEL_NAMES:
        assert model_name(spec, scoped=True) == scoped, spec
        assert model_name(spec, scoped=False) == unscoped, spec


def test_picker_labels_preserve_model_and_reasoning_ids(controls):
    spec = "openai-codex:gpt-6.3-astra"
    controls.models[spec] = ModelCatalogEntry(
        spec=spec,
        provider="chatgpt",
        model_id="gpt-6.3-astra",
        reasoning_levels=["high", "xhigh", "max"],
    )
    controls.set_value("model", spec)
    controls.set_value("reasoning", "xhigh")

    model, reasoning = controls.options()
    names = {option.value: option.name for option in model.options}
    assert names[spec] == "ChatGPT · GPT-6.3 Astra"
    assert names["sample:a"] == "sample · A"
    assert [(option.value, option.name) for option in reasoning.options] == [
        ("high", "High"),
        ("xhigh", "Extra"),
        ("max", "Max"),
    ]
    assert (model.current_value, reasoning.current_value) == (spec, "xhigh")


def test_per_model_controls(controls):
    controls.set_value("reasoning", "medium")
    assert controls.effort == "medium"
    controls.set_value("fast", value=True)
    assert controls.options()[-1].current_value is True
    controls.set_value("model", "sample:b")
    assert controls.fast is None
    assert [opt.current_value for opt in controls.options()] == ["sample:b", "high"]
    for key, value in (("reasoning", "low"), ("model", "missing"), ("fast", True)):
        with pytest.raises(RequestError):
            controls.set_value(key, value)
    request = make_request(controls, [acp.TextContentBlock(text="hello")], message_id="request")
    assert request.model_override == "sample:b"
    assert request.reasoning_effort == "high"


def test_acp_claude_5_6_controls_expose_efforts_and_omit_unadvertised_fast_mode(tmp_path):
    levels = ["low", "medium", "high", "xhigh", "max"]
    rows = [
        ModelCatalogEntry(
            spec="claude:claude-opus-5-6",
            provider="claude",
            model_id="claude-opus-5-6",
            reasoning_levels=levels,
            context_window=1_000_000,
        ),
        ModelCatalogEntry(
            spec="claude:claude-sonnet-5-6",
            provider="claude",
            model_id="claude-sonnet-5-6",
            reasoning_levels=levels,
            context_window=1_000_000,
        ),
        ModelCatalogEntry(
            spec="claude:claude-opus-5-5",
            provider="claude",
            model_id="claude-opus-5-5",
            reasoning_levels=levels,
            context_window=1_000_000,
            fast_supported=True,
        ),
    ]
    info = SessionInfo(
        thread_id="id",
        workspace=str(tmp_path),
        model="claude:claude-opus-5-6",
        reasoning_effort="high",
        reasoning_levels=levels,
        skills_count=0,
    )
    scoped = Controls.from_rows(info, rows, "claude")
    opts = scoped.options()
    assert [opt.config_id for opt in opts] == ["model", "reasoning"]
    model_opt, reasoning_opt = opts
    assert {opt.value: opt.name for opt in model_opt.options} == {
        "claude:claude-opus-5-6": "Claude Opus 5.6",
        "claude:claude-sonnet-5-6": "Claude Sonnet 5.6",
        "claude:claude-opus-5-5": "Claude Opus 5.5",
    }
    assert [opt.value for opt in reasoning_opt.options] == levels
    with pytest.raises(RequestError):
        scoped.set_value("fastMode", value=True)
    scoped.set_value("model", "claude:claude-opus-5-5")
    assert [opt.config_id for opt in scoped.options()] == ["model", "reasoning", "fastMode"]


def test_acp_claude_sonnet_5_6_cold_start_and_refreshed_controls(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    levels = ["low", "medium", "high", "xhigh", "max"]
    monkeypatch.setattr("py_agent.providers.catalog.load_cached_provider_models", lambda **_kw: {})
    monkeypatch.setattr(
        "py_agent.providers.catalog.check_provider_status",
        lambda prefix, **_kw: SimpleNamespace(
            installed=prefix == "claude",
            signed_in=prefix == "claude",
            error=None,
        ),
    )
    cold_rows = [
        _catalog_entry(item)
        for item in discover_model_catalog(
            PySettings(workspace=tmp_path, enabled_plugins=("claude",)),
            subscriptions=frozenset({"claude"}),
        )
    ]
    info = SessionInfo(
        thread_id="id",
        workspace=str(tmp_path),
        model="claude:claude-sonnet-5-6",
        reasoning_effort="high",
        reasoning_levels=levels,
        skills_count=0,
    )
    scoped = Controls.from_rows(info, cold_rows, "claude")
    cold_opts = scoped.options()
    assert [opt.config_id for opt in cold_opts] == ["model", "reasoning"]
    assert "claude:claude-sonnet-5-6" in {opt.value for opt in cold_opts[0].options}
    assert [opt.value for opt in cold_opts[1].options] == levels

    refreshed_rows = [
        _catalog_entry(
            CatalogModel(
                spec="claude:claude-sonnet-5-6",
                provider="claude",
                model_id="claude-sonnet-5-6",
                available=True,
                source="live",
                metadata=DiscoveredModel(
                    id="claude-sonnet-5-6",
                    efforts=tuple(levels),
                    context_window=1_000_000,
                    fast_supported=None,
                ),
            )
        )
    ]
    scoped.refresh(refreshed_rows, "claude")
    refreshed_opts = scoped.options()
    assert [opt.config_id for opt in refreshed_opts] == ["model", "reasoning"]
    assert [opt.value for opt in refreshed_opts[1].options] == levels


async def test_multimodal_agui_and_replay(controls, tmp_path):
    doc = tmp_path / "some file.txt"
    doc.write_text("attached text")
    (tmp_path / "ignore.txt").write_text("unrequested text")
    blocks = acp.PromptRequest.model_validate(
        {
            "sessionId": "id",
            "prompt": [
                {"type": "text", "text": "Compare"},
                {"type": "resource_link", "uri": doc.as_uri(), "name": "file"},
                {
                    "type": "resource",
                    "resource": {"uri": "editor://selection", "text": "@ignore.txt"},
                },
                {"type": "image", "data": "YWJj", "mimeType": "image/png"},
            ],
        }
    ).prompt
    request = make_request(controls, blocks, message_id="request")
    assert request.file_references == (doc.name,)
    payload = await build_run_input(request, tmp_path)
    parsed = parse_agent_payload(payload.model_dump_json(by_alias=True).encode())
    assert parsed.user_message_id == request.user_message_id
    assert "attached text" in parsed.prompt
    assert "unrequested text" not in parsed.prompt
    assert parsed.images == request.images
    message = PyAGUIAdapter.load_messages(payload.messages)[0]
    part = message.parts[0]
    assert isinstance(part, UserPromptPart)
    assert isinstance(part.content, list)
    image = part.content[-1]
    assert isinstance(image, BinaryContent)
    assert image.data == b"abc"
    snapshot = MessagesSnapshotEvent(messages=payload.messages)
    user, end = Projection(tmp_path).replay(snapshot)
    assert isinstance(end, acp.SessionReplayComplete)
    assert isinstance(user, acp.UserMessageUpdate)
    assert user.content is not None
    assert user.content[-1] == blocks[-1]


def test_reject_bad_inputs_and_escaping_links(controls, tmp_path):
    link = tmp_path / "link"
    link.symlink_to(tmp_path.parent)
    resource = acp.ResourceContentBlock.model_validate({"name": "x", "uri": (link / "x").as_uri()})
    image = acp.ImageContentBlock(data="???", mime_type="image/jpeg")
    for blocks in ([], [resource], [image], [acp.TextContentBlock(text=" ")]):
        with pytest.raises(RequestError):
            make_request(controls, blocks, message_id="request")


def test_client_mcp_configs(tmp_path):
    servers = acp.NewSessionRequest.model_validate(
        {
            "cwd": str(tmp_path),
            "mcpServers": [
                {
                    "type": "stdio",
                    "name": "one",
                    "command": "cmd",
                    "args": ["tools"],
                    "env": [{"name": "KEY", "value": "value"}],
                },
                {
                    "type": "http",
                    "name": "two",
                    "url": "https://example.com/mcp",
                    "headers": [{"name": "X-Test", "value": "test"}],
                },
            ],
        }
    ).mcp_servers
    assert servers is not None
    configs = mcp_configs(servers)
    assert configs["one"].args == ["tools"]
    assert configs["one"].env == {"KEY": "value"}
    assert configs["two"].headers == {"X-Test": "test"}
    with pytest.raises(RequestError):
        mcp_configs(servers * 2)


def test_interleaved_tool_arguments_and_unfinished_calls(tmp_path):
    view = Projection(tmp_path)
    for key in ("a", "b"):
        (start,) = view.event(ToolCallStartEvent(tool_call_id=key, tool_call_name="read_file"))
        assert start.status == "pending"
        assert not list(view.event(ToolCallArgsEvent(tool_call_id=key, delta='{"path":')))
    assert not list(view.event(ToolCallArgsEvent(tool_call_id="b", delta='"x"}')))
    (running,) = view.event(ToolCallEndEvent(tool_call_id="b"))
    assert isinstance(running, acp.SessionToolCallUpdate)
    assert running.locations is not None
    assert running.locations[0].path == str(tmp_path / "x")
    (invalid,) = view.event(ToolCallEndEvent(tool_call_id="a"))
    assert invalid.raw_input == '{"path":'
    (result,) = view.event(
        ToolCallResultEvent(
            message_id="m",
            tool_call_id="b",
            content="error",
            metadata={"py.tool_outcome": "failed"},
        )
    )
    assert result.status == "failed"
    (closed,) = view.finish("cancelled")
    assert (closed.tool_call_id, closed.status) == ("a", "cancelled")


def test_reasoning_citations_and_activity(tmp_path):
    view = Projection(tmp_path)
    (thought,) = view.event(ReasoningMessageContentEvent(message_id="t", delta="thinking"))
    assert thought.session_update == "agent_thought_chunk"
    (end,) = view.event(ReasoningMessageEndEvent(message_id="t"))
    assert end.message_id == thought.message_id
    metadata = {"py.sources": [{"url": "https://example.com/"}]}
    source, done = view.event(TextMessageEndEvent(message_id="m", metadata=metadata))
    assert isinstance(source, acp.AgentMessageChunk)
    assert isinstance(source.content, acp.TextContentBlock)
    assert "https://example.com/" in source.content.text
    assert done.message_id == source.message_id

    def activity(name, **content):
        (update,) = view.event(
            ActivitySnapshotEvent(message_id="activity", activity_type=name, content=content)
        )
        return update

    assert activity(ACTIVITY_CONTEXT_USAGE, usedTokens=42, windowTokens=100).used == 42
    change = {"summary": "plan", "detail": "", "plan": []}
    assert activity(ACTIVITY_PANEL_CHANGE, change=change).session_update == "plan_removed"
    assert activity("py.compaction", status="started").status == "in_progress"
    assert activity("py.compaction", status="finished").status == "completed"


def test_link_passthrough_and_rejected_attachments(controls, tmp_path):
    link = acp.ResourceContentBlock.model_validate(
        {"name": "docs", "uri": "https://example.org/docs"}
    )
    request = make_request(controls, [link], message_id="user")
    assert request.prompt == "https://example.org/docs"
    assert not request.file_references
    long_path = (tmp_path / ("segment/" * 520) / "doc").as_uri()
    for block in (
        acp.AudioContentBlock(data="YQ==", mime_type="audio/wav"),
        acp.ImageContentBlock(data="YQ==", mime_type="text/plain"),
        acp.ResourceContentBlock.model_validate({"name": "file", "uri": long_path}),
    ):
        with pytest.raises(RequestError) as error:
            make_request(controls, [block], message_id="user")
        assert error.value.code == -32602


def test_rejected_mcp_transports():
    for server in (acp.StdioMcpServer(name="bad", command="  "), acp.OtherMcpServer(type="sse")):
        with pytest.raises(RequestError) as error:
            mcp_configs([server])
        assert error.value.code == -32602


def test_replay_thought_tool_and_plan(tmp_path):
    call = ToolCall(id="tool", function=FunctionCall(name="write_plan", arguments="{}"))
    change = {"summary": "step", "detail": "", "plan": [{"content": "Test", "status": "blocked"}]}
    messages = [
        ReasoningMessage(id="thought", content="Start by testing."),
        AssistantMessage(id="assistant", tool_calls=[call]),
        ToolMessage(
            id="result",
            tool_call_id="tool",
            content=[TextPart(text="one"), TextPart(text="two")],
            metadata={ACTIVITY_PANEL_CHANGE: change},
        ),
    ]
    thought, start, finish, plan, end = Projection(tmp_path).replay(
        MessagesSnapshotEvent(messages=messages)
    )
    assert isinstance(end, acp.SessionReplayComplete)
    assert isinstance(thought, acp.AgentThoughtUpdate)
    assert thought.message_id == "thought"
    assert isinstance(start, acp.SessionToolCallUpdate)
    assert isinstance(finish, acp.SessionToolCallUpdate)
    assert start.tool_call_id == finish.tool_call_id == "tool"
    assert (start.status, finish.status) == ("in_progress", "completed")
    assert finish.raw_output == "one\ntwo"
    assert isinstance(plan, acp.SessionPlanUpdate)
    assert isinstance(plan.plan, acp.PlanUpdateItems)
    assert plan.plan.entries[0].content == "Blocked: Test"


def test_incomplete_activities_and_non_plan_panels(tmp_path):
    view = Projection(tmp_path)
    for name, details in (
        (ACTIVITY_CODE_MODE_TOOL, {"status": "started"}),
        (ACTIVITY_PANEL_CHANGE, {"change": {"summary": "unrelated", "detail": "panel"}}),
        (ACTIVITY_PANEL_CHANGE, {"change": {"plan": "malformed"}}),
    ):
        event = ActivitySnapshotEvent(message_id="event", activity_type=name, content=details)
        assert not list(view.event(event))
    event = ActivitySnapshotEvent(
        message_id="compact", activity_type="py.compaction", content={"status": "started"}
    )
    (start,) = view.event(event)
    (finish,) = view.finish("cancelled")
    assert isinstance(start, acp.SessionCompactionUpdate)
    assert isinstance(finish, acp.SessionCompactionUpdate)
    assert start.compaction_id == finish.compaction_id
    assert finish.status == "cancelled"
