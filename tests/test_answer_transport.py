"""Wire round-trip, HTTP/SSE transport, citations, and interactive client tests."""

import io
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import httpx2
import pytest
from acp.experimental.v2 import schema as acp
from ag_ui.core import BaseEvent, CustomEvent, Event, RunAgentInput, TextMessageStartEvent
from ag_ui.encoder import EventEncoder
from pydantic import TypeAdapter
from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, CombinedCapability, WrapperCapability
from pydantic_ai.messages import (
    Citation,
    ModelMessage,
    ModelRequest,
    OperatorSource,
    OperatorText,
    PartStartEvent,
    TextPart,
    WebCitationSource,
)
from pydantic_ai.models.function import (
    AgentInfo,
    DeltaToolCall,
    FunctionModel,
    FunctionStreamedResponse,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.refine_output import RefineOutput
from pydantic_ai_harness.require_verification import (
    DEFAULT_REQUIRE_VERIFICATION_INSTRUCTIONS,
    RequireVerification,
)
from pydantic_ai_harness.wrap_up_at_limits import WrapUpPart
from textual.app import App, ComposeResult
from textual.containers import VerticalScroll

from py_agent.config import PySettings
from py_agent.core.agent.answer_policy import (
    AnswerPolicyEvent,
    _has_wrap_up,
    capability_may_redirect,
    redirect_capability_types,
)
from py_agent.core.session import LocalRuntime
from py_agent.core.session.agui import PyAGUIEventStream
from py_agent.interfaces.acp.events import Projection
from py_agent.interfaces.cli import run_headless
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui.transcript.sources import SourceList
from py_agent.interfaces.tui.transcript.stream import TranscriptStreamController
from py_agent.interfaces.tui.transcript.widgets import AssistantMessageView, ToolCallCard
from py_agent.plugins import PluginContext, PluginRegistry, PyPlugin
from py_agent.protocol import (
    EVENT_ANSWER,
    PROVISIONAL_TEXT_KEY,
    RunRequest,
    is_provisional_text,
    parse_answer_disposition,
)


class _CapPlugin(PyPlugin):
    def __init__(self, factory: Callable[[], AbstractCapability[None]]) -> None:
        self.name = "transport-cap"
        self.description = "Transport test capability."
        self._factory = factory

    def agent_capability(self, ctx: PluginContext) -> AbstractCapability[None]:
        _ = ctx
        return self._factory()


def _registry(factory: Callable[[], AbstractCapability[None]]) -> PluginRegistry:
    registry = PluginRegistry()
    registry.register(_CapPlugin(factory))
    return registry


def _write_call() -> dict[int, DeltaToolCall]:
    return {
        0: DeltaToolCall(
            name="run_code",
            json_args=json.dumps({"code": "await write_file(path='c.py', content='Z = 1\\n')"}),
        )
    }


def test_event_encoder_and_type_adapter_round_trip() -> None:
    encoder, adapter = EventEncoder(), TypeAdapter(Event)
    start = TextMessageStartEvent(
        message_id="msg-1", role="assistant", metadata={PROVISIONAL_TEXT_KEY: True}
    )
    disp = CustomEvent(name=EVENT_ANSWER, value={"status": "superseded", "messageIds": ["msg-1"]})
    parsed_start = adapter.validate_json(encoder.encode(start).removeprefix("data: ").strip())
    parsed_disp = adapter.validate_json(encoder.encode(disp).removeprefix("data: ").strip())
    assert isinstance(parsed_start, TextMessageStartEvent)
    assert is_provisional_text(parsed_start.metadata)
    assert isinstance(parsed_disp, CustomEvent)
    answer_disp = parse_answer_disposition(parsed_disp)
    assert answer_disp is not None
    assert (answer_disp.status, answer_disp.message_ids) == ("superseded", ("msg-1",))


async def test_remote_http_runtime_plain_json_and_error_paths(tmp_path: Path) -> None:
    async def stream_redirect(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        _ = info
        req = sum(1 for m in messages if m.kind == "request")
        if req == 1:
            yield _write_call()
            return
        yield f"candidate {req}"

    settings = PySettings(
        workspace=tmp_path,
        enabled_plugins=(),
        session_db=tmp_path / ".py" / "http.db",
    )
    local = LocalRuntime(
        settings,
        model=FunctionModel(stream_function=stream_redirect),
        plugins=_registry(lambda: RequireVerification(max_attempts=1)),
    )
    async with local:
        transport = httpx2.ASGITransport(app=create_http_app(local))
        plain_out, plain_err = io.StringIO(), io.StringIO()
        code = await run_headless(
            RemoteHttpRuntime("http://testserver", transport=transport),
            RunRequest(thread_id="http-plain", prompt="Edit"),
            stdout=plain_out,
            stderr=plain_err,
        )
        assert code == 0
        assert plain_out.getvalue() == "candidate 3\n"
        assert plain_err.getvalue() == ""

        json_out, json_err = io.StringIO(), io.StringIO()
        code = await run_headless(
            RemoteHttpRuntime("http://testserver", transport=transport),
            RunRequest(thread_id="http-json", prompt="Edit"),
            json_events=True,
            stdout=json_out,
            stderr=json_err,
        )
        assert code == 0
        assert json_err.getvalue() == ""
        raw_json = json_out.getvalue()
        assert DEFAULT_REQUIRE_VERIFICATION_INSTRUCTIONS not in raw_json
        events = [json.loads(line) for line in raw_json.splitlines() if line.strip()]
        text = "".join(ev["delta"] for ev in events if ev.get("type") == "TEXT_MESSAGE_CONTENT")
        assert "candidate 2" in text
        assert "candidate 3" in text
        assert any(
            ev.get("type") == "TEXT_MESSAGE_START"
            and (ev.get("metadata") or {}).get(PROVISIONAL_TEXT_KEY) is True
            for ev in events
        )
        assert any(
            ev.get("type") == "CUSTOM"
            and ev.get("name") == EVENT_ANSWER
            and (ev.get("value") or {}).get("status") == "superseded"
            for ev in events
        )
        assert any(ev.get("type") == "TOOL_CALL_RESULT" for ev in events)

    async def stream_draft(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        _ = info
        req = sum(1 for m in messages if m.kind == "request")
        yield f"draft {req}"

    err_settings = PySettings(
        workspace=tmp_path,
        enabled_plugins=(),
        session_db=tmp_path / ".py" / "http-err.db",
        request_limit=2,
    )
    err_local = LocalRuntime(
        err_settings,
        model=FunctionModel(stream_function=stream_draft),
        plugins=_registry(lambda: RefineOutput(rounds=2)),
    )
    async with err_local:
        err_transport = httpx2.ASGITransport(app=create_http_app(err_local))
        err_out, err_err = io.StringIO(), io.StringIO()
        code = await run_headless(
            RemoteHttpRuntime("http://testserver", transport=err_transport),
            RunRequest(thread_id="http-limit", prompt="Draft"),
            stdout=err_out,
            stderr=err_err,
        )
        assert code == 1
        assert err_out.getvalue() == ""
        assert "request_limit" in err_err.getvalue()
        err_json_out = io.StringIO()
        code = await run_headless(
            RemoteHttpRuntime("http://testserver", transport=err_transport),
            RunRequest(thread_id="http-limit-json", prompt="Draft"),
            json_events=True,
            stdout=err_json_out,
        )
        assert code == 1
        assert "RUN_ERROR" in err_json_out.getvalue()


async def test_citations_isolated_to_final_answer_and_intact_in_tui_and_acp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def cited_stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        _ = info
        req = sum(1 for m in messages if m.kind == "request")
        if req == 1:
            yield _write_call()
            return
        yield "CITED:superseded" if req == 2 else "CITED:accepted"

    orig_map = FunctionStreamedResponse._map_item

    def map_cited(self, item):
        if item in ("CITED:superseded", "CITED:accepted"):
            url = (
                "https://superseded.example/1"
                if item == "CITED:superseded"
                else "https://accepted.example/2"
            )
            title = "Superseded" if item == "CITED:superseded" else "Accepted"
            part = TextPart("Done.", citations=[Citation([WebCitationSource(url, title=title)])])
            yield self._parts_manager.handle_part(vendor_part_id="content", part=part)
            return
        yield from orig_map(self, item)

    monkeypatch.setattr(FunctionStreamedResponse, "_map_item", map_cited)

    settings = PySettings(
        workspace=tmp_path,
        enabled_plugins=(),
        session_db=tmp_path / ".py" / "cited.db",
    )
    model = FunctionModel(stream_function=cited_stream)
    local = LocalRuntime(
        settings,
        model=model,
        plugins=_registry(lambda: RequireVerification(max_attempts=1)),
    )

    async with local:
        plain_out, plain_err = io.StringIO(), io.StringIO()
        code = await run_headless(
            local,
            RunRequest(thread_id="cited-plain", prompt="Edit"),
            stdout=plain_out,
            stderr=plain_err,
        )
        assert code == 0
        assert plain_err.getvalue() == ""
        assert plain_out.getvalue() == "Done.\n\nSources\n1. https://accepted.example/2\n"
        assert "superseded.example" not in plain_out.getvalue()

        json_out = io.StringIO()
        code = await run_headless(
            local,
            RunRequest(thread_id="cited-json", prompt="Edit"),
            json_events=True,
            stdout=json_out,
        )
        assert code == 0
        json_text = json_out.getvalue()
        assert "https://superseded.example/1" in json_text
        assert "https://accepted.example/2" in json_text
        assert DEFAULT_REQUIRE_VERIFICATION_INSTRUCTIONS not in json_text

        captured = [
            event
            async for event in local.run_stream(
                RunRequest(thread_id="cited-clients", prompt="Edit")
            )
        ]

    await _assert_interactive_clients_keep_both(tmp_path, captured)


async def _assert_interactive_clients_keep_both(tmp_path: Path, captured: list[BaseEvent]) -> None:
    projection = Projection(tmp_path)
    acp_updates = [update for ev in captured for update in projection.event(ev)]
    acp_text = "".join(
        u.content.text
        for u in acp_updates
        if isinstance(u, acp.AgentMessageChunk) and isinstance(u.content, acp.TextContentBlock)
    )
    assert acp_text.count("Done.") == 2
    assert "https://superseded.example/1" in acp_text
    assert "https://accepted.example/2" in acp_text
    assert any(isinstance(u, acp.SessionToolCallUpdate) for u in acp_updates)

    class _TranscriptHarness(App[None]):
        def compose(self) -> ComposeResult:
            yield VerticalScroll(id="transcript")

    app = _TranscriptHarness()
    controller = TranscriptStreamController()
    async with app.run_test() as pilot:
        transcript = app.query_one("#transcript", VerticalScroll)
        for ev in captured:
            await controller.handle_event(transcript, ev)
        await controller.finalize()
        await pilot.pause()
        assistants = list(app.query(AssistantMessageView))
        assert len(assistants) == 2
        assert all("Done." in view.full_text for view in assistants)
        assert len(list(app.query(ToolCallCard))) >= 1
        assert len(list(app.query(SourceList))) == 2


async def test_policy_helpers_cover_fallback_and_non_redirecting_caps() -> None:
    assert not capability_may_redirect(AbstractCapability(), wrapped_up=False)
    nested = CombinedCapability(capabilities=[WrapperCapability(wrapped=RequireVerification())])
    assert redirect_capability_types([nested]) == (RequireVerification,)
    run_input = RunAgentInput(
        thread_id="t", run_id="r", state={}, messages=[], tools=[], context=[], forwarded_props={}
    )
    stream = PyAGUIEventStream(run_input)
    assert [ev async for ev in stream.handle_event(AnswerPolicyEvent(provisional=True))] == []
    started = [
        ev async for ev in stream.handle_event(PartStartEvent(index=0, part=TextPart("cand")))
    ]
    start = next(ev for ev in started if isinstance(ev, TextMessageStartEvent))
    assert is_provisional_text(start.metadata)
    (fallback,) = [ev async for ev in stream.handle_event(AnswerPolicyEvent(provisional=False))]
    assert isinstance(fallback, CustomEvent)
    assert fallback.timestamp is not None
    assert fallback.value == {"status": "superseded", "messageIds": [start.message_id]}
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    part = WrapUpPart(content=OperatorText("Wrap"), source=OperatorSource(), limit="request_limit")
    assert _has_wrap_up(ctx, [ModelRequest(parts=[part])])
