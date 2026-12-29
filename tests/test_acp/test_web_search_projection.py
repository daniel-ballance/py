"""ACP projection and live/replay parity for built-in web_search and workspace tools."""

from collections.abc import AsyncIterator
from pathlib import Path
from typing import cast

import pytest
from acp import schema as v1
from acp.agent import AgentSideConnection
from acp.experimental.v2 import schema as acp
from ag_ui.core import (
    ActivitySnapshotEvent,
    AssistantMessage,
    FunctionCall,
    MessagesSnapshotEvent,
    ToolCall,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
    ToolMessage,
)
from ag_ui.core import TextPart as AguiTextPart
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    TextPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel, FunctionStreamedResponse
from pydantic_ai.native_tools import WebSearchTool

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.core.session.agui import dump_snapshot
from py_agent.interfaces.acp.events import Projection, tool
from py_agent.interfaces.acp.v1 import LegacyClient
from py_agent.protocol import ACTIVITY_CODE_MODE_TOOL, RunRequest


class _SearchModel(FunctionModel):
    @classmethod
    def supported_native_tools(cls):
        return frozenset({WebSearchTool})


async def _answer(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
    yield "Done."


def _tool_updates(updates: list[object]) -> list[acp.SessionToolCallUpdate]:
    return [u for u in updates if isinstance(u, acp.SessionToolCallUpdate)]


def _text(update: acp.SessionToolCallUpdate) -> str:
    assert update.content is not None
    assert len(update.content) == 1
    block = update.content[0].content
    assert isinstance(block, acp.TextContentBlock)
    return block.text


def _raw_dict(update: acp.SessionToolCallUpdate) -> dict[str, object]:
    assert isinstance(update.raw_output, dict)
    return update.raw_output


def _legacy(capture: object) -> LegacyClient:
    return LegacyClient(cast("AgentSideConnection", capture))


class _V1Capture:
    def __init__(self) -> None:
        self.updates: list[v1.ToolCallStart | v1.ToolCallProgress] = []

    async def session_update(
        self, session_id: str, update: v1.ToolCallStart | v1.ToolCallProgress
    ) -> None:
        assert session_id == "s"
        self.updates.append(update)


@pytest.mark.integration
async def test_builtin_web_search_live_and_replay_parity_with_opaque_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def emit(self):
        yield self._parts_manager.handle_part(
            vendor_part_id="ws-call",
            part=NativeToolCallPart("web_search", None, "ws_1", provider_name="openai-codex"),
        )
        for ev in self._parts_manager.handle_tool_call_delta_events(
            vendor_part_id="ws-call",
            args={"type": "search", "query": "python 3.15 lazy imports"},
        ):
            yield ev
        yield self._parts_manager.handle_part(
            vendor_part_id="ws-ret",
            part=NativeToolReturnPart(
                "web_search", {"status": "completed"}, "ws_1", provider_name="openai-codex"
            ),
        )
        yield self._parts_manager.handle_part(vendor_part_id="txt", part=TextPart("Summary."))

    monkeypatch.setattr(FunctionStreamedResponse, "_get_event_iterator", emit)
    settings = PySettings(workspace=tmp_path, enabled_plugins=("web",))
    async with LocalRuntime(settings, model=_SearchModel(stream_function=_answer)) as runtime:
        events = [e async for e in runtime.run_stream(RunRequest(thread_id="t", prompt="search"))]
        snapshot = await runtime.load_messages_snapshot("t")

    live_view = Projection(tmp_path)
    live = _tool_updates([u for e in events for u in live_view.event(e)])
    replayed = _tool_updates(list(Projection(tmp_path).replay(snapshot)))

    assert len(live) == 3
    pending, running, done = live
    assert (pending.kind, pending.status, pending.title) == ("fetch", "pending", "web_search")
    assert (running.kind, running.status) == ("fetch", "in_progress")
    assert running.title == "web_search python 3.15 lazy imports"
    assert running.raw_input == {"type": "search", "query": "python 3.15 lazy imports"}
    assert running.locations == []
    assert done.status == "completed"
    assert done.raw_output == {
        "status": "completed",
        "action": "search",
        "query": "python 3.15 lazy imports",
        "summary": "Web search completed: python 3.15 lazy imports",
    }
    assert _text(done) == "Web search completed: python 3.15 lazy imports"
    assert '{"status":"completed"}' not in str(done)
    assert replayed == [running, done]

    capture = _V1Capture()
    legacy = _legacy(capture)
    for update in live:
        await legacy.session_update("s", update)
    assert [u.session_update for u in capture.updates] == [
        "tool_call",
        "tool_call_update",
        "tool_call_update",
    ]
    assert capture.updates[0].kind == "fetch"
    assert capture.updates[1].title == "web_search python 3.15 lazy imports"


@pytest.mark.integration
async def test_failed_builtin_web_search_live_and_replay_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def emit(self):
        parts = [
            NativeToolCallPart(
                "web_search", {"query": "failing query"}, "ws_fail", provider_name="claude"
            ),
            NativeToolReturnPart(
                "web_search",
                "Rate limit exceeded",
                "ws_fail",
                outcome="failed",
                provider_name="claude",
            ),
            TextPart("Could not search."),
        ]
        for idx, part in enumerate(parts):
            yield self._parts_manager.handle_part(vendor_part_id=idx, part=part)

    monkeypatch.setattr(FunctionStreamedResponse, "_get_event_iterator", emit)
    settings = PySettings(workspace=tmp_path, enabled_plugins=("web",))
    async with LocalRuntime(settings, model=_SearchModel(stream_function=_answer)) as runtime:
        events = [e async for e in runtime.run_stream(RunRequest(thread_id="t", prompt="search"))]
        snapshot = await runtime.load_messages_snapshot("t")

    live_view = Projection(tmp_path)
    live = _tool_updates([u for e in events for u in live_view.event(e)])
    replayed = _tool_updates(list(Projection(tmp_path).replay(snapshot)))

    assert len(live) == 3
    assert live[1:] == replayed
    done = live[2]
    assert done.status == "failed"
    assert done.raw_output == {
        "status": "failed",
        "query": "failing query",
        "error": "Rate limit exceeded",
    }
    assert _text(done) == "Rate limit exceeded"


@pytest.mark.parametrize(
    ("name", "args", "expected_title"),
    [
        ("web_search", {"type": "search", "query": "  python\n3.15  "}, "web_search python 3.15"),
        ("web_search", {"queries": ["python 3.15", "pep 810"]}, "web_search python 3.15, pep 810"),
        ("web_search", {"queries": ["solo"]}, "web_search solo"),
        ("web_search", {"action": {"query": "nested query"}}, "web_search nested query"),
        (
            "web_search",
            {"type": "open_page", "url": "https://docs.python.org/3.15/"},
            "web_search https://docs.python.org/3.15/",
        ),
        (
            "web_search",
            {
                "type": "find_in_page",
                "pattern": "lazy import",
                "url": "https://docs.python.org/3.15/",
            },
            "web_search lazy import · https://docs.python.org/3.15/",
        ),
        (
            "web_search",
            {"urls": ["https://a.test", "https://b.test"]},
            "web_search https://a.test, https://b.test",
        ),
        ("web_search", {"path": "ignored.py"}, "web_search"),
        ("web_search", "not-a-dict", "web_search"),
        ("web_fetch", {"url": "https://example.org/docs"}, "web_fetch https://example.org/docs"),
        ("web_fetch", {"urls": ["https://a.test"]}, "web_fetch https://a.test"),
    ],
)
def test_web_tool_titles_kind_and_empty_locations(
    tmp_path: Path, name: str, args: object, expected_title: str
) -> None:
    update = tool(name, "call-1", args, tmp_path)
    assert update.kind == "fetch"
    assert update.title == expected_title
    assert update.locations == []


def _run_web_case(
    tmp_path: Path, args_json: str, content: str | list[AguiTextPart], *, error: str | None = None
) -> tuple[acp.SessionToolCallUpdate, acp.SessionToolCallUpdate]:
    live_view = Projection(tmp_path)
    live_updates: list[object] = []
    live_updates.extend(
        live_view.event(ToolCallStartEvent(tool_call_id="w1", tool_call_name="web_search"))
    )
    if args_json:
        live_updates.extend(live_view.event(ToolCallArgsEvent(tool_call_id="w1", delta=args_json)))
    live_updates.extend(live_view.event(ToolCallEndEvent(tool_call_id="w1")))
    live_updates.extend(
        live_view.event(ToolCallResultEvent(message_id="m1", tool_call_id="w1", content=content))
    )
    replay_snapshot = MessagesSnapshotEvent(
        messages=[
            AssistantMessage(
                id="a1",
                tool_calls=[
                    ToolCall(
                        id="w1",
                        function=FunctionCall(name="web_search", arguments=args_json or "{}"),
                    )
                ],
            ),
            ToolMessage(id="m1", tool_call_id="w1", content=content, error=error),
        ]
    )
    live_calls = _tool_updates(live_updates)
    replay_calls = _tool_updates(list(Projection(tmp_path).replay(replay_snapshot)))
    if error is None:
        assert live_calls[1:] == replay_calls
    return live_calls[-1], replay_calls[-1]


def test_web_search_result_shapes_avoid_blank_and_opaque_previews(tmp_path: Path) -> None:
    # OpenAI sources + results (text & image)
    done, _ = _run_web_case(
        tmp_path,
        '{"type":"search","query":"python 3.15"}',
        '{"status":"completed","sources":[{"type":"url","url":"https://peps.python.org/"}],'
        '"results":[{"type":"text_result","title":"Python Docs","url":"https://docs.python.org/",'
        '"snippet":"Release highlights"},{"type":"image_result","caption":"Chart",'
        '"source_website_url":"https://charts.test/1"}]}',
    )
    assert done.status == "completed"
    done_out = _raw_dict(done)
    assert done_out["sources"] == [{"url": "https://peps.python.org/"}]
    assert isinstance(done_out["results"], list)
    assert len(done_out["results"]) == 2
    assert "- Python Docs (https://docs.python.org/)\n  Release highlights" in _text(done)
    assert "- https://charts.test/1\n  Chart" in _text(done)

    # OpenAI sources only
    sources_only, _ = _run_web_case(
        tmp_path,
        '{"type":"search","query":"pep 810"}',
        '{"status":"completed","sources":[{"type":"url","url":"https://peps.python.org/pep-0810/"}]}',
    )
    assert _text(sources_only) == "- https://peps.python.org/pep-0810/"

    # OpenAI open_page and find_in_page
    opened, _ = _run_web_case(
        tmp_path, '{"type":"open_page","url":"https://example.org/p"}', '{"status":"completed"}'
    )
    assert _text(opened) == "Opened https://example.org/p"
    found, _ = _run_web_case(
        tmp_path,
        '{"type":"find_in_page","pattern":"async","url":"https://example.org/p"}',
        '{"status":"completed"}',
    )
    assert _text(found) == 'Searched page for "async" in https://example.org/p'

    # Blank / empty JSON / null / empty list
    for raw in ("", "{}", "null"):
        blank, _ = _run_web_case(tmp_path, '{"queries":["q1","q2"]}', raw)
        assert blank.status == "completed"
        assert _text(blank) == "Web search completed: q1, q2"
        assert _raw_dict(blank)["queries"] == ["q1", "q2"]

    empty_list, _ = _run_web_case(tmp_path, '{"query":"nothing"}', "[]")
    assert _text(empty_list) == "Web search completed (0 results): nothing"
    assert _raw_dict(empty_list)["results"] == []

    empty_dict_results, _ = _run_web_case(
        tmp_path, '{"query":"none"}', '{"status":"completed","results":[]}'
    )
    assert _text(empty_dict_results) == "Web search completed (0 results): none"

    # Anthropic results strip encrypted_content
    anthropic, _ = _run_web_case(
        tmp_path,
        '{"query":"claude"}',
        '[{"type":"web_search_result","title":"Anthropic","url":"https://anthropic.com",'
        '"page_age":"1d","encrypted_content":"SUPER_SECRET_CIPHERTEXT"}]',
    )
    assert "SUPER_SECRET_CIPHERTEXT" not in str(anthropic)
    assert _raw_dict(anthropic)["results"] == [
        {"title": "Anthropic", "url": "https://anthropic.com", "pageAge": "1d"}
    ]
    assert _text(anthropic) == "- Anthropic (https://anthropic.com)"

    # Google grounding list
    gemini, _ = _run_web_case(
        tmp_path,
        '{"queries":["pep 810"]}',
        '[{"title":"PEP 810","uri":"https://peps.python.org/pep-0810/"}]',
    )
    assert _raw_dict(gemini)["sources"] == [
        {"title": "PEP 810", "url": "https://peps.python.org/pep-0810/"}
    ]
    assert _text(gemini) == "- PEP 810 (https://peps.python.org/pep-0810/)"


def test_web_search_errors_extra_payloads_and_fallback_paths(tmp_path: Path) -> None:
    err_code, _ = _run_web_case(
        tmp_path,
        '{"query":"quota"}',
        '{"type":"web_search_tool_result_error","error_code":"max_uses_exceeded"}',
    )
    assert err_code.status == "failed"
    assert _text(err_code) == "Web search failed (max_uses_exceeded): quota"

    nested_err, _ = _run_web_case(tmp_path, '{"query":"rate"}', '{"error":{"message":"slow down"}}')
    assert nested_err.status == "failed"
    assert _text(nested_err) == "Web search failed (slow down): rate"

    str_err, _ = _run_web_case(tmp_path, '{"query":"down"}', '{"error":"search unavailable"}')
    assert str_err.status == "failed"
    assert _text(str_err) == "Web search failed (search unavailable): down"

    malformed, _ = _run_web_case(tmp_path, '{"query":"bad json"}', "{not valid json")
    assert malformed.status == "completed"
    assert _text(malformed) == "{not valid json"

    incomplete, _ = _run_web_case(tmp_path, '{"query":"cut"}', '{"status":"incomplete"}')
    assert incomplete.status == "failed"
    assert _text(incomplete) == "Web search incomplete: cut"

    extra_dict, _ = _run_web_case(tmp_path, '{"query":"custom"}', '{"answer":"yes"}')
    assert _raw_dict(extra_dict)["data"] == {"answer": "yes"}
    assert '"answer": "yes"' in _text(extra_dict)

    str_list, _ = _run_web_case(tmp_path, '{"query":"strings"}', '["alpha","beta"]')
    assert _text(str_list) == "alpha\nbeta"

    unknown_list, _ = _run_web_case(tmp_path, '{"query":"raw"}', '[{"foo":"bar"}]')
    assert _raw_dict(unknown_list)["results"] == [{"foo": "bar"}]

    text_parts, _ = _run_web_case(
        tmp_path, '{"query":"parts"}', [AguiTextPart(text="Plain snippet")]
    )
    assert _text(text_parts) == "Plain snippet"

    # ToolCallResultEvent arriving directly after ToolCallArgsEvent (without ToolCallEndEvent)
    view = Projection(tmp_path)
    list(view.event(ToolCallStartEvent(tool_call_id="w2", tool_call_name="web_search")))
    list(view.event(ToolCallArgsEvent(tool_call_id="w2", delta='{"query":"buffered"}')))
    (direct,) = view.event(
        ToolCallResultEvent(message_id="m2", tool_call_id="w2", content='{"status":"completed"}')
    )
    assert isinstance(direct, acp.SessionToolCallUpdate)
    assert _text(direct) == "Web search completed: buffered"

    # Nested Code Mode fallback web_search keeps kind="fetch"
    nested_event = ActivitySnapshotEvent(
        message_id="a",
        activity_type=ACTIVITY_CODE_MODE_TOOL,
        content={
            "toolCallId": "rc__1",
            "toolName": "web_search",
            "summary": "Search  guide",
            "status": "started",
        },
    )
    (nested_row,) = view.event(nested_event)
    assert isinstance(nested_row, acp.SessionToolCallUpdate)
    assert (nested_row.name, nested_row.kind, nested_row.title) == (
        "web_search",
        "fetch",
        "Search  guide",
    )


@pytest.mark.integration
async def test_interrupted_native_web_search_without_return_provider_replays_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def emit(self):
        parts = [
            NativeToolCallPart(
                "web_search", {"query": "interrupted query"}, "ws_int", provider_name="openai"
            ),
            NativeToolReturnPart(
                "web_search",
                {"status": "completed"},
                "ws_int",
                outcome="interrupted",
                provider_name=None,
            ),
            TextPart("Stopped."),
        ]
        for idx, part in enumerate(parts):
            yield self._parts_manager.handle_part(vendor_part_id=idx, part=part)

    monkeypatch.setattr(FunctionStreamedResponse, "_get_event_iterator", emit)
    settings = PySettings(workspace=tmp_path, enabled_plugins=("web",))
    async with LocalRuntime(settings, model=_SearchModel(stream_function=_answer)) as runtime:
        events = [e async for e in runtime.run_stream(RunRequest(thread_id="t", prompt="search"))]
        snapshot = await runtime.load_messages_snapshot("t")

    live_view = Projection(tmp_path)
    live = _tool_updates([u for e in events for u in live_view.event(e)])
    replayed = _tool_updates(list(Projection(tmp_path).replay(snapshot)))
    assert live[2].status == "failed"
    assert _raw_dict(live[2])["status"] == "failed"
    assert _text(live[2]) == "Web search failed: interrupted query"
    assert replayed == live[1:]

    direct = dump_snapshot(
        [
            ModelResponse(
                parts=[
                    NativeToolCallPart(
                        "web_search",
                        {"query": "interrupted query"},
                        "ws_int",
                        provider_name="openai",
                    ),
                    NativeToolReturnPart(
                        "web_search",
                        {"status": "completed"},
                        "ws_int",
                        outcome="interrupted",
                        provider_name=None,
                    ),
                    NativeToolCallPart(
                        "web_search",
                        {"type": "open_page", "url": "https://example.org/p"},
                        "ws_open",
                        provider_name="openai",
                    ),
                    NativeToolReturnPart(
                        "web_search",
                        {"status": "completed"},
                        "ws_open",
                        outcome="interrupted",
                        provider_name="openai",
                    ),
                    NativeToolCallPart(
                        "web_search",
                        {
                            "type": "find_in_page",
                            "pattern": "async",
                            "url": "https://example.org/p",
                        },
                        "ws_find",
                        provider_name="openai",
                    ),
                    NativeToolReturnPart(
                        "web_search",
                        {"status": "completed"},
                        "ws_find",
                        outcome="interrupted",
                        provider_name="openai",
                    ),
                ]
            )
        ]
    )
    direct_updates = _tool_updates(list(Projection(tmp_path).replay(direct)))
    done_updates = [u for u in direct_updates if u.status == "failed"]
    assert len(done_updates) == 3
    assert [_raw_dict(u)["status"] for u in done_updates] == ["failed", "failed", "failed"]
    assert [_text(u) for u in done_updates] == [
        "Web search failed: interrupted query",
        "Web page open failed: https://example.org/p",
        'Page search failed for "async" in https://example.org/p',
    ]


@pytest.mark.integration
async def test_interrupted_open_page_live_and_replay_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def emit(self):
        parts = [
            NativeToolCallPart(
                "web_search",
                {"type": "open_page", "url": "https://example.org/p"},
                "ws_open_live",
                provider_name="openai",
            ),
            NativeToolReturnPart(
                "web_search",
                {"status": "completed"},
                "ws_open_live",
                outcome="interrupted",
                provider_name="openai",
            ),
            TextPart("Stopped."),
        ]
        for idx, part in enumerate(parts):
            yield self._parts_manager.handle_part(vendor_part_id=idx, part=part)

    monkeypatch.setattr(FunctionStreamedResponse, "_get_event_iterator", emit)
    settings = PySettings(workspace=tmp_path, enabled_plugins=("web",))
    async with LocalRuntime(settings, model=_SearchModel(stream_function=_answer)) as runtime:
        events = [e async for e in runtime.run_stream(RunRequest(thread_id="t", prompt="open"))]
        snapshot = await runtime.load_messages_snapshot("t")

    live_view = Projection(tmp_path)
    live = _tool_updates([u for e in events for u in live_view.event(e)])
    replayed = _tool_updates(list(Projection(tmp_path).replay(snapshot)))
    assert live[2].status == "failed"
    assert _raw_dict(live[2])["status"] == "failed"
    assert _text(live[2]) == "Web page open failed: https://example.org/p"
    assert replayed == live[1:]


def test_workspace_grep_list_files_and_shell_projection_unchanged(tmp_path: Path) -> None:
    grep_path = tool("grep", "g1", {"pattern": "TODO", "path": "src"}, tmp_path)
    assert (grep_path.kind, grep_path.title) == ("search", "grep src")
    assert grep_path.locations == [acp.ToolCallLocation(path=str(tmp_path / "src"))]

    grep_pat = tool("grep", "g2", {"pattern": "TODO"}, tmp_path)
    assert (grep_pat.kind, grep_pat.title, grep_pat.locations) == ("search", "grep TODO", [])

    listed = tool("list_files", "l1", {"path": "src"}, tmp_path)
    assert (listed.kind, listed.title) == ("search", "list_files src")
    assert listed.locations == [acp.ToolCallLocation(path=str(tmp_path / "src"))]

    shell = tool("shell", "s1", {"command": "pytest -q"}, tmp_path)
    assert (shell.kind, shell.title, shell.locations) == ("execute", "shell pytest -q", [])

    # Empty grep/list_files results keep empty string raw_output and TextContentBlock unchanged.
    for tool_name in ("grep", "list_files"):
        view = Projection(tmp_path)
        list(view.event(ToolCallStartEvent(tool_call_id="e1", tool_call_name=tool_name)))
        list(view.event(ToolCallArgsEvent(tool_call_id="e1", delta='{"path":"src"}')))
        list(view.event(ToolCallEndEvent(tool_call_id="e1")))
        (done,) = view.event(ToolCallResultEvent(message_id="m", tool_call_id="e1", content=""))
        assert isinstance(done, acp.SessionToolCallUpdate)
        assert done.status == "completed"
        assert done.raw_output == ""
        assert _text(done) == ""
