"""Provider selection, programmable web tools and citation display at the AG-UI boundary."""

import json
from collections.abc import AsyncIterator
from io import StringIO
from pathlib import Path

import httpx2
import pytest
from ag_ui.core import AssistantMessage, EventType, TextMessageEndEvent, ToolMessage
from pydantic_ai import ModelMessage, Tool
from pydantic_ai.messages import (
    Citation,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    TextPart,
    ToolReturnPart,
    WebCitationSource,
)
from pydantic_ai.models.function import (
    AgentInfo,
    DeltaToolCall,
    DeltaToolCalls,
    FunctionModel,
    FunctionStreamedResponse,
)
from pydantic_ai.native_tools import WebFetchTool, WebSearchTool

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.core.session.agui import dump_snapshot
from py_agent.interfaces.cli.runner import run_headless_stream
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.tools.card import ToolCallCard
from py_agent.interfaces.tui.transcript.sources import SourceList
from py_agent.plugins.builtin import builtin_registry, web
from py_agent.protocol import ACTIVITY_CODE_MODE_TOOL, RunRequest
from py_agent.protocol.sources import SOURCES, read_sources


@pytest.fixture
def settings(tmp_path: Path) -> PySettings:
    return PySettings(workspace=tmp_path, enabled_plugins=("web",))


async def _answer(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
    yield "Answer."


class Neither(FunctionModel):
    @classmethod
    def supported_native_tools(cls):
        return frozenset()


class SearchOnly(FunctionModel):
    @classmethod
    def supported_native_tools(cls):
        return frozenset({WebSearchTool})


class Both(FunctionModel):
    @classmethod
    def supported_native_tools(cls):
        return frozenset({WebSearchTool, WebFetchTool})

    def unsupported_native_tool_settings(self, native_tool):
        return native_tool.restricting_settings


@pytest.fixture
def local_tools(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    async def search(query: str) -> list[dict[str, str]]:
        calls.append(query)
        return [{"href": "https://example.org/one", "body": "intermediate search snippet"}]

    def fetch_tool(*, allowed_domains, blocked_domains):
        async def fetch(url: str) -> dict[str, str]:
            calls.append(url)
            return {
                "content": "first line\nsecond line",
                "filters": str((allowed_domains, blocked_domains)),
            }

        return Tool(fetch, name="web_fetch")

    monkeypatch.setitem(
        vars(web), "duckduckgo_search_tool", lambda: Tool(search, name="duckduckgo_search")
    )
    monkeypatch.setitem(vars(web), "web_fetch_tool", fetch_tool)
    return calls


@pytest.mark.parametrize(
    "config",
    [
        {"native": False, "local": False},
        {"search": False, "fetch": False},
        {"allowed_domains": []},
        {"blocked_domains": ["  "]},
        {"allowed_domains": ["https://bad.test/path"]},
        {"allowed_domains": ["a.test"], "blocked_domains": ["b.test"]},
        {"native": False, "allowed_domains": ["example.org"]},
        {"unknown": True},
    ],
)
def test_invalid_web_config_is_rejected(config: dict) -> None:
    with pytest.raises(ValueError, match="WebOptions"):
        web.WebOptions.model_validate(config)


@pytest.mark.usefixtures("local_tools")
@pytest.mark.parametrize(
    ("model", "config", "native", "local"),
    [
        (Both, {}, ["web_search", "web_fetch"], []),
        (SearchOnly, {}, ["web_search"], ["web_fetch"]),
        (Neither, {}, [], ["web_fetch", "web_search"]),
        (Both, {"native": False}, [], ["web_fetch", "web_search"]),
        (Neither, {"local": False}, [], []),
        (Both, {"search": False}, ["web_fetch"], []),
        (SearchOnly, {"fetch": False}, ["web_search"], []),
        (Both, {"blocked_domains": ["test.org"]}, [], ["web_fetch"]),
    ],
)
async def test_selection_per_operation(settings: PySettings, model, config, native, local) -> None:
    settings.plugins = {"web": config}
    async with LocalRuntime(settings, model=model(stream_function=_answer)) as runtime:
        events = [e async for e in runtime.run_stream(RunRequest(thread_id="main", prompt="test"))]
        assert events[-1].type == EventType.RUN_FINISHED
        info = runtime.session_info("main")
        assert info.tool_names == ["run_code"]
        assert info.native_tool_names == native
        assert [n for n in info.nested_tool_names if n.startswith("web_")] == local
        if "blocked_domains" in config:
            assert info.tool_notes == ["web_search unavailable with blocked_domains on this model."]


async def test_one_script_can_process_search_and_fetch_results(
    settings: PySettings, local_tools: list[str]
) -> None:
    async def script(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        assert [t.name for t in info.function_tools] == ["run_code"]
        if len(messages) == 1:
            code = """hits = await web_search(query='guide')
page = await web_fetch(url=hits[0]['href'])
page['content'].splitlines()[0]"""
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
        else:
            part = messages[-1].parts[0]
            assert isinstance(part, ToolReturnPart)
            assert "first line" in str(part.content)
            assert "second line" not in str(part.content)
            assert "intermediate search snippet" not in str(part.content)
            yield "Done"

    async with LocalRuntime(settings, model=Neither(stream_function=script)) as runtime:
        events = [e async for e in runtime.run_stream(RunRequest(thread_id="main", prompt="test"))]
        assert events[-1].type == EventType.RUN_FINISHED, events[-1]
        assert local_tools == ["guide", "https://example.org/one"]
        assert "Search  guide" in str(events)
        assert "Fetch  https://example.org/one" in str(events)
        snapshot = await runtime.load_messages_snapshot("main")
        result = next(m for m in snapshot.messages if isinstance(m, ToolMessage))
        assert (result.metadata or {})[ACTIVITY_CODE_MODE_TOOL] == [
            "Search  guide",
            "Fetch  https://example.org/one",
        ]
        assert "intermediate search snippet" not in str(result.metadata)


async def test_filtered_fetch_applies_filters_after_switching_models(
    settings: PySettings, local_tools: list[str]
) -> None:
    settings.plugins = {"web": {"allowed_domains": [" example.org "]}}

    async def fetch(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 3:
            yield {
                0: DeltaToolCall(
                    name="run_code",
                    json_args=json.dumps({"code": "await web_fetch(url='https://example.org')"}),
                )
            }
        else:
            part = messages[-1].parts[0]
            assert isinstance(part, ToolReturnPart)
            assert "(['example.org'], None)" in str(part.content)
            yield "done"

    async with LocalRuntime(settings, model=SearchOnly(stream_function=_answer)) as runtime:
        runtime._override_models.cache["test:other", None, None] = Both(stream_function=fetch)
        request = RunRequest(thread_id="main", prompt="go")
        _ = [e async for e in runtime.run_stream(request)]
        assert runtime.session_info("main").native_tool_names == ["web_search"]
        events = [
            e
            async for e in runtime.run_stream(
                request.model_copy(update={"model_override": "test:other"})
            )
        ]
        assert events[-1].type == EventType.RUN_FINISHED, events[-1]
        assert local_tools == ["https://example.org"]
        assert runtime.session_info("main").native_tool_names == []
        assert "web_search" not in runtime.session_info("main").nested_tool_names


async def test_missing_extra_preserves_native_and_explains_local_only_error(
    settings: PySettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(**_kwargs):
        raise ImportError

    for name in ("duckduckgo_search_tool", "web_fetch_tool"):
        monkeypatch.setitem(vars(web), name, missing)
    async with LocalRuntime(settings, model=SearchOnly(stream_function=_answer)) as runtime:
        assert "--extra web" in str(runtime.session_info("main").tool_notes)
        _ = [e async for e in runtime.run_stream(RunRequest(thread_id="main", prompt="hi"))]
        assert runtime.session_info("main").native_tool_names == ["web_search"]
    settings.plugins = {"web": {"native": False}}
    with pytest.raises(ValueError, match="--extra web"):
        LocalRuntime(settings, model=Both(stream_function=_answer))
    settings.plugins = {"web": {"local": False}}
    async with LocalRuntime(settings, model=Both(stream_function=_answer)) as runtime:
        assert not runtime.session_info("main").tool_notes


def _cited(text: str) -> TextPart:
    sources = [
        WebCitationSource("https://example.org/doc", title="[blue]Guide\nHere"),
        WebCitationSource("https://example.org/doc"),
        WebCitationSource("javascript:void(0)"),
    ]
    return TextPart(text, citations=[Citation(sources)])


def test_snapshot_groups_adjacent_citations_without_reusing_them() -> None:
    snap = dump_snapshot(
        [
            ModelResponse(parts=[TextPart("Answer.")]),
            ModelResponse(parts=[_cited("An"), _cited("swer.")]),
            ModelResponse(parts=[TextPart("Answer.")]),
        ]
    )
    assert [read_sources(m.metadata) for m in snap.messages] == [
        [],
        [{"title": "[blue]Guide Here", "url": "https://example.org/doc"}],
        [],
    ]
    assert not read_sources(
        {
            SOURCES: [
                {"url": "file:///test"},
                {"url": "https://[bad"},
                {"url": "https://u:pw@host/"},
                12,
            ]
        }
    )


@pytest.fixture
def cited_model(monkeypatch: pytest.MonkeyPatch) -> SearchOnly:
    async def emit(self):
        parts = [
            NativeToolCallPart(
                "web_search", {"query": "reference guide"}, "ws", provider_name="test"
            ),
            NativeToolReturnPart("web_search", {"status": "completed"}, "ws", provider_name="test"),
            _cited("Answer."),
        ]
        for i, part in enumerate(parts):
            yield self._parts_manager.handle_part(vendor_part_id=i, part=part)

    monkeypatch.setattr(FunctionStreamedResponse, "_get_event_iterator", emit)
    return SearchOnly(stream_function=_answer)


@pytest.mark.tui
async def test_native_card_and_sources_round_trip_over_http(
    settings: PySettings, cited_model: SearchOnly
) -> None:
    async with LocalRuntime(settings, model=cited_model) as runtime:
        transport = httpx2.ASGITransport(app=create_http_app(runtime))
        async with RemoteHttpRuntime("http://test", transport=transport) as remote:
            events = [e async for e in remote.run_stream(RunRequest(thread_id="main", prompt="go"))]
            assert events[-1].type == EventType.RUN_FINISHED, events[-1]
            end = next(e for e in reversed(events) if isinstance(e, TextMessageEndEvent))
            snap = await remote.load_messages_snapshot("main")
            answer = next(
                m
                for m in snap.messages
                if isinstance(m, AssistantMessage) and m.content is not None
            )
            assert (
                read_sources(end.metadata)
                == read_sources(answer.metadata)
                == [{"url": "https://example.org/doc", "title": "[blue]Guide Here"}]
            )
            app = PyApp(remote, settings, plugins=builtin_registry(settings), thread_id="main")
            async with app.run_test(size=(94, 32)) as pilot:
                await pilot.pause()
                card = app.query_one(ToolCallCard)
                assert "Search  reference guide" in str(card._header_view.render())
                assert card.size.height == 1
                card.on_click()
                assert "completed" in str(card._result_view.render())
                view = app.query_one(SourceList)
                assert "Sources · 1" in str(view.render())
                view.on_click()
                assert "[blue]Guide Here" in str(view.render())
                assert "https://example.org/doc" in str(view.render())


async def test_cli_citations(settings: PySettings, cited_model: SearchOnly) -> None:
    async with LocalRuntime(settings, model=cited_model) as runtime:
        output = StringIO()
        assert (
            await run_headless_stream(
                runtime, RunRequest(thread_id="main", prompt="test"), stdout=output
            )
            == 0
        )
        assert "1. https://example.org/doc" in output.getvalue()


@pytest.mark.usefixtures("local_tools")
async def test_switch_back_to_native_removes_both_local_tools(settings: PySettings) -> None:
    async with LocalRuntime(settings, model=Both(stream_function=_answer)) as runtime:
        runtime._override_models.cache["test:offline", None, None] = Neither(
            stream_function=_answer
        )
        for override in (None, "test:offline", None):
            req = RunRequest(thread_id="swap", prompt="hi", model_override=override)
            events = [event async for event in runtime.run_stream(req)]
            assert events[-1].type == EventType.RUN_FINISHED
            info = runtime.session_info("swap")
            nested = set(info.nested_tool_names).intersection(web.WEB_TOOLS)
            assert nested == (set(web.WEB_TOOLS) if override else set())
            assert set(info.native_tool_names) == (set() if override else set(web.WEB_TOOLS))
