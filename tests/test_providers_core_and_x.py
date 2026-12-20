"""Tests for shared provider infrastructure, FastMCP bridge, X Subscription, and registry."""

from __future__ import annotations

import asyncio
import json
import stat
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import httpx2
import pytest
from pydantic import TypeAdapter
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    BinaryContent,
    InstructionBaselinePart,
    InstructionPart,
    ModelRequest,
    ModelResponse,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestContext, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.native_tools import (
    CodeExecutionTool,
    ImageGenerationTool,
    WebSearchTool,
    XSearchTool,
)
from pydantic_ai.providers import Provider
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition

from py_agent.bootstrap.cli import main as cli_main
from py_agent.bootstrap.commands import print_provider_statuses
from py_agent.config import PySettings
from py_agent.core.agent.reasoning import clamp_reasoning_for_model, supported_reasoning_levels
from py_agent.providers._bridge_turns import BridgeTurnCoordinator
from py_agent.providers._bridged_model import BridgedAgentModel, BridgedStreamedResponse
from py_agent.providers._common import (
    ToolResultPayload,
    bridge_tool_definitions,
    drain_queue,
    extract_instructions,
    extract_latest_tool_returns,
    extract_latest_user_attachments,
    extract_latest_user_prompt,
    latest_conversation_id,
    managed_async_http_client,
    shielded_reset,
)
from py_agent.providers._history_seed import serialize_history_seed
from py_agent.providers._mcp_bridge import FastMCPToolBridge
from py_agent.providers._storage import JsonCredentialStore
from py_agent.providers.registry import (
    check_provider_status,
    is_custom_subscription_model,
    login_provider,
    parse_provider_model,
    resolve_model,
)
from py_agent.providers.x.auth import XOAuthFlow
from py_agent.providers.x.credentials import (
    StoredXCredentialSource,
    TokenResponse,
    XCredentials,
    account_name,
    credentials_from_token_response,
    refresh_credentials,
)
from py_agent.providers.x.model import XModel
from py_agent.providers.x.provider import XProvider

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    from pydantic_ai.messages import ModelMessage, ModelResponseStreamEvent


def test_credential_store_permissions_and_ara_fallback(tmp_path: Path) -> None:
    primary = tmp_path / "py"
    legacy = tmp_path / "ara"
    legacy.mkdir()
    (legacy / "credentials-x.json").write_text(
        json.dumps({"access_token": "legacy-tok"}), encoding="utf-8"
    )

    store = JsonCredentialStore(fallback_dir=primary, legacy_dir=legacy, use_keyring=False)
    assert store.has("x") is True
    assert json.loads(store.load_raw("x") or "{}")["access_token"] == "legacy-tok"

    adapter = TypeAdapter(XCredentials)
    creds = XCredentials(access_token="py-tok", refresh_token="ref-tok", expires_at=9999999999)
    store.save_model("x", creds, adapter)

    saved_file = primary / "credentials-x.json"
    assert saved_file.is_file()
    mode = stat.S_IMODE(saved_file.stat().st_mode)
    assert mode == 0o600
    loaded = store.load_model("x", adapter)
    assert loaded is not None
    assert loaded.access_token == "py-tok"

    store.save_json("x/custom", {"ok": True})
    assert store.has("x/custom") is True
    store.delete("x")
    assert json.loads(store.load_raw("x") or "{}")["access_token"] == "legacy-tok"

    isolated = JsonCredentialStore(fallback_dir=tmp_path / "empty", use_keyring=False)
    assert isolated.has("x") is False
    (tmp_path / "empty").mkdir(exist_ok=True)
    (tmp_path / "empty" / "credentials-bad.json").write_text("not-json", encoding="utf-8")
    assert isolated.has("bad") is False


def test_common_message_and_tool_helpers() -> None:
    img = BinaryContent(data=b"abc", media_type="image/png")
    req1 = ModelRequest(
        parts=[UserPromptPart(content=["hello", img])],
        instructions="Follow rules.",
        conversation_id="conv-1",
    )
    resp1 = ModelResponse(
        parts=[
            TextPart(content="calling tool"),
            ToolCallPart(tool_name="read_file", args={"path": "a.py"}, tool_call_id="c1"),
        ]
    )
    req2 = ModelRequest(
        parts=[
            ToolReturnPart(tool_name="read_file", content={"lines": 3}, tool_call_id="c1"),
            UserPromptPart(content="next question"),
        ],
        conversation_id="conv-2",
    )
    messages: list[ModelMessage] = [req1, resp1, req2]
    assert extract_instructions(messages) == "Follow rules."
    assert extract_instructions(messages, [InstructionPart(content="Extra.")]) == "Extra."
    assert extract_latest_user_prompt(messages) == "next question"
    assert extract_latest_user_attachments([req1]) == [img]
    assert extract_latest_tool_returns(messages)[0].tool_call_id == "c1"
    assert latest_conversation_id(messages) == "conv-2"
    seed = serialize_history_seed(messages)
    assert "calling tool" in seed
    assert "read_file" in seed
    assert "next question" in seed

    params = ModelRequestParameters(
        function_tools=[ToolDefinition(name="shell", description="run")],
        output_tools=[ToolDefinition(name="final_result", description="out")],
    )
    assert [t.name for t in bridge_tool_definitions(params)] == ["shell", "final_result"]


@pytest.mark.asyncio
async def test_common_queue_reset_and_http_client() -> None:
    q: asyncio.Queue[int] = asyncio.Queue()
    q.put_nowait(1)
    q.put_nowait(2)
    drain_queue(q)
    assert q.empty()

    ran = False

    async def _teardown() -> None:
        nonlocal ran
        ran = True

    await shielded_reset(_teardown)
    assert ran is True

    async with managed_async_http_client(None) as client:
        assert isinstance(client, httpx2.AsyncClient)

    existing = httpx2.AsyncClient()
    async with managed_async_http_client(existing) as reused:
        assert reused is existing
    await existing.aclose()


@pytest.mark.asyncio
async def test_bridge_turn_coordinator_and_live_fastmcp_bridge() -> None:
    turns = BridgeTurnCoordinator(ignore_tool_summary=True)
    turns.begin_turn()
    turns.expect_call("call-1", "echo", {"text": "hi"})
    with turns.bind_http_turn():
        waiter = asyncio.create_task(
            turns.await_tool_result("echo", {"text": "hi", "toolSummary": "ignored"})
        )
        await asyncio.sleep(0)
        delivered = turns.deliver_tool_results(
            [ToolResultPayload(tool_name="echo", content="pong", tool_call_id="call-1")]
        )
        assert delivered is True
        payload = await waiter
        assert (payload.content, payload.is_error) == ("pong", False)
    assert turns.finish_turn() is True

    turns.begin_turn()
    turns.expect_call("call-2", "echo", {"text": "cancel"})
    with turns.bind_http_turn():
        cancelled_waiter = asyncio.create_task(turns.await_tool_result("echo", {"text": "cancel"}))
        await asyncio.sleep(0)
        turns.cancel_pending("aborted")
        cancelled_payload = await cancelled_waiter
        assert "aborted" in cancelled_payload.content
        assert cancelled_payload.is_error is True

    bridge = FastMCPToolBridge(server_name="py")
    bridge.sync_tools(
        [
            ToolDefinition(
                name="ping",
                description="Ping tool",
                parameters_json_schema={
                    "type": "object",
                    "properties": {"msg": {"type": "string"}},
                    "required": ["msg"],
                },
            )
        ]
    )
    assert bridge.mcp_tool_prefix() == "mcp__py__"
    assert bridge.strip_prefix("mcp__py__ping") == "ping"
    await bridge.start()
    try:
        assert bridge.url.startswith("http://127.0.0.1:")
        async with httpx2.AsyncClient() as client:
            unauth = await client.post(bridge.url, json={})
            assert unauth.status_code == 401
        assert "Authorization" in bridge.headers
        assert bridge.mcp_http_config["type"] == "http"
    finally:
        await bridge.stop()


class _FakeProvider(Provider[None]):
    @property
    def name(self) -> str:
        return "fake-sub"

    @property
    def base_url(self) -> str:
        return "fake-sub://local"

    @property
    def client(self) -> None:
        return None


class _FakeSession:
    def __init__(self, *, leave_pending: bool = False) -> None:
        self.prompt_pending = False
        self.leave_pending = leave_pending
        self.reset_calls = 0
        self.abandon_calls = 0
        self.last_settings: ModelSettings | None = None

    async def reset(self) -> None:
        self.reset_calls += 1
        self.prompt_pending = False

    async def cancel_stream(self) -> None:
        self.prompt_pending = False

    async def abandon_step(self) -> None:
        self.abandon_calls += 1

    async def start_or_resume_step(
        self,
        *,
        messages: Sequence[ModelMessage],
        instructions: str,
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> None:
        _ = (messages, instructions, model_request_parameters)
        self.last_settings = model_settings
        self.prompt_pending = self.leave_pending


class _FakeBridgedStream(BridgedStreamedResponse):
    _complete: bool = True

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        for ev in self._parts_manager.handle_text_delta(vendor_part_id=0, content="ok"):
            yield ev
        self.step_complete = self._complete


class _FakeBridgedModel(BridgedAgentModel):
    def __init__(self, session: _FakeSession, *, complete: bool = True) -> None:
        super().__init__("demo", provider=_FakeProvider(), session=session)
        self._complete = complete

    def _build_streamed_response(
        self, model_request_parameters: ModelRequestParameters
    ) -> StreamedResponse:
        resp = _FakeBridgedStream(
            model_request_parameters=model_request_parameters,
            _model_name=self._model_name,
            _provider_name=self._provider.name,
            _provider_url=self._provider.base_url,
        )
        resp._complete = self._complete
        return resp


@pytest.mark.asyncio
async def test_bridged_agent_model_lifecycle_and_abort_keeps_session() -> None:
    session = _FakeSession()
    model = _FakeBridgedModel(session)
    req = ModelRequest(parts=[UserPromptPart(content="hi")])
    params = ModelRequestParameters(thinking="high")
    response = await model.request([req], ModelSettings(), params)
    assert response.text == "ok"
    assert session.last_settings is not None
    assert session.last_settings.get("thinking") == "high"
    assert model.system == "fake-sub"
    assert model.base_url == "fake-sub://local"
    assert model.unsupported_native_tool_settings(WebSearchTool()) == (
        WebSearchTool().restricting_settings
    )
    await model.__aexit__()
    assert session.reset_calls == 1

    incomplete_session = _FakeSession()
    incomplete_model = _FakeBridgedModel(incomplete_session, complete=False)
    async with incomplete_model.request_stream([req], None, ModelRequestParameters()):
        pass
    assert incomplete_session.abandon_calls == 1
    assert incomplete_session.reset_calls == 0


@pytest.mark.asyncio
async def test_x_oauth_flow_credentials_provider_and_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("anyio.sleep", _no_sleep)
    assert account_name() == "x"
    assert account_name("work") == "x@work"

    poll_count = 0

    def _handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal poll_count
        url = str(request.url)
        if url.endswith("/.well-known/openid-configuration"):
            return httpx2.Response(
                200,
                json={
                    "device_authorization_endpoint": "https://auth.test/device",
                    "token_endpoint": "https://auth.test/token",
                },
            )
        if url == "https://auth.test/device":
            return httpx2.Response(
                200,
                json={
                    "device_code": "dev-1",
                    "user_code": "ABCD-1234",
                    "verification_uri": "https://auth.test/verify",
                    "expires_in": 60,
                    "interval": 1,
                },
            )
        if url in {"https://auth.test/token", "https://auth.test/oauth2/token"}:
            body = request.content.decode("utf-8")
            if "grant_type=refresh_token" in body:
                return httpx2.Response(
                    200,
                    json={
                        "access_token": "refreshed-access",
                        "refresh_token": "refreshed-rt",
                        "expires_in": 3600,
                    },
                )
            poll_count += 1
            if poll_count == 1:
                return httpx2.Response(400, json={"error": "authorization_pending"})
            return httpx2.Response(
                200,
                json={
                    "access_token": "x-access",
                    "refresh_token": "x-refresh",
                    "expires_in": 3600,
                },
            )
        return httpx2.Response(404)

    transport = httpx2.MockTransport(_handler)
    async with httpx2.AsyncClient(transport=transport) as client:
        flow = XOAuthFlow(issuer="https://auth.test", client_id="cid", http_client=client)
        challenge = await flow.start()
        assert challenge.user_code == "ABCD-1234"
        creds = await flow.wait_for_authorization()
        assert creds.access_token == "x-access"
        refreshed = await refresh_credentials(
            creds,
            http_client=client,
            client_id="cid",
            settings=PySettings(x_auth_url="https://auth.test"),
        )
        assert refreshed.access_token == "refreshed-access"

    store = JsonCredentialStore(fallback_dir=tmp_path, use_keyring=False)
    source = StoredXCredentialSource(profile="work", store=store)
    await source.save(creds)
    loaded = await source.load()
    assert loaded.access_token == "x-access"
    store.delete(source.account)
    assert store.has("x@work") is False

    token_creds = credentials_from_token_response(
        TokenResponse(access_token="tok", refresh_token="rt", expires_in=10)
    )
    assert token_creds.expires_at_datetime is not None
    assert token_creds.expires_at_datetime > datetime.now(UTC) - timedelta(seconds=5)


def test_bridged_child_receives_tagged_task_text_without_metadata() -> None:
    prompt = UserPromptPart(content=["Task", TextContent("Reply CHILD_OK", metadata="private")])
    request = ModelRequest(parts=[prompt])
    assert extract_latest_user_prompt([request]) == "Task\nReply CHILD_OK"
    assert serialize_history_seed([request]) == "Task\nReply CHILD_OK"
    history = serialize_history_seed([request, ModelResponse(parts=[TextPart(content="ok")])])
    assert "Reply CHILD_OK" in history
    assert "private" not in history


def test_x_provider_and_model_native_tools() -> None:
    creds = XCredentials(access_token="x-access", refresh_token="x-refresh", expires_at=9999999999)
    provider = XProvider(credentials=creds)
    assert provider.name == "x"
    assert provider.canonical_system == "xai"
    assert provider._auth_headers(creds) == {"Authorization": "Bearer x-access"}
    profile = XProvider.model_profile("grok-4.7")
    assert profile is not None
    assert profile.get("openai_responses_supports_websocket") is False

    model = XModel("grok-4.7", provider=provider)
    assert model.profile.get("openai_responses_supports_websocket") is False
    assert model.batch_max_requests is None
    assert WebSearchTool in XModel.supported_native_tools()
    assert XSearchTool in XModel.supported_native_tools()
    assert CodeExecutionTool in XModel.supported_native_tools()
    assert "allowed_domains" not in model.unsupported_native_tool_settings(WebSearchTool())

    native_params = ModelRequestParameters(
        native_tools=[
            WebSearchTool(allowed_domains=["example.com"]),
            XSearchTool(allowed_x_handles=["xai"], enable_image_understanding=True),
            CodeExecutionTool(),
        ]
    )
    serialized = model._get_native_tools(native_params)
    assert [t["type"] for t in serialized] == ["web_search", "x_search", "code_interpreter"]
    with pytest.raises(UserError, match="not supported"):
        model._get_native_tools(ModelRequestParameters(native_tools=[ImageGenerationTool()]))

    prepared = model._prepare_responses_settings(
        [ModelRequest(parts=[UserPromptPart(content="hi")], conversation_id="conv-x")],
        {},
    )
    assert prepared["extra_headers"] == {"x-grok-conv-id": "conv-x"}


@pytest.mark.asyncio
async def test_registry_reasoning_and_providers_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert parse_provider_model("x@work:grok-4.7") == ("x", "work", "grok-4.7")
    assert parse_provider_model("claude:claude-opus-4-7") == ("claude", None, "claude-opus-4-7")
    assert parse_provider_model("invalid") is None
    assert is_custom_subscription_model("google-ai:gemini-4-neon") is True
    assert is_custom_subscription_model("openai-codex:gpt-6.3-astra") is False

    assert resolve_model("openai-codex:gpt-6.3-astra") == "openai-codex:gpt-6.3-astra"
    claude_model = resolve_model("claude:claude-opus-4-7")
    assert isinstance(claude_model, Model)
    assert claude_model.system == "claude"
    google_model = resolve_model("google-ai:gemini-4-neon")
    assert isinstance(google_model, Model)
    assert google_model.system == "google-ai"

    store = JsonCredentialStore(fallback_dir=tmp_path, use_keyring=False)
    x_status = check_provider_status("x", store=store)
    assert x_status.installed is True
    assert x_status.signed_in is False
    assert check_provider_status("unknown").installed is False

    with pytest.raises(UserError, match="Unsupported login provider"):
        await login_provider("unknown")

    assert "high" in supported_reasoning_levels("claude:claude-opus-4-7")
    assert "high" in supported_reasoning_levels("google-ai:gemini-2.5-pro")
    assert "high" in supported_reasoning_levels("x@work:grok-4.7")
    assert clamp_reasoning_for_model("claude:claude-opus-4-7", "high") == "high"

    assert print_provider_statuses() == 0
    table_out = capsys.readouterr().out
    assert "openai-codex" in table_out
    assert "claude" in table_out
    assert "google-ai" in table_out
    assert cli_main(["--providers"]) == 0
    assert "openai-codex" in capsys.readouterr().out
    assert cli_main(["providers"]) == 0
    assert "openai-codex" in capsys.readouterr().out


async def test_x_native_compaction_prepares_deltas_without_mutating_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    creds = XCredentials(access_token="x-access", refresh_token="x-refresh", expires_at=9999999999)
    model = XModel("grok-4.7", provider=XProvider(credentials=creds))
    baseline = InstructionBaselinePart(instructions=[])
    prompt = UserPromptPart(content="hello")
    history = ModelRequest(parts=[baseline, prompt])
    request = ModelRequestContext(
        model=model,
        messages=[history],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
    )
    response = ModelResponse(parts=[TextPart(content="ok")])

    async def compact(self, ctx, *, instructions):
        assert self is model
        assert instructions == "retain the question"
        assert ctx.messages[0].parts == [prompt]
        return response

    monkeypatch.setattr(OpenAIResponsesModel, "compact_messages", compact)
    assert await model.compact_messages(request, instructions="retain the question") is response
    assert history.parts == [baseline, prompt]
