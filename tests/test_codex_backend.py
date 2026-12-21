"""Codex sign-in honours CODEX_HOME, and a configured backend URL carries the subscription."""

import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx2
import pytest
from pydantic import ValidationError
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.openai_codex import OpenAICodexModel

from py_agent._shims.pydantic_ai_slim.codex_loopback import LoopbackHttp
from py_agent.config import PySettings
from py_agent.providers import check_provider_status, resolve_model
from py_agent.providers.codex import codex_provider
from py_agent.providers.discovery import discover_openai_codex_models

_MODELS = json.dumps({"models": [{"slug": "gpt-gateway", "visibility": "list"}]}).encode()


def _sign_in(folder: Path, access: str = "access-1") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    tokens = {"access_token": access, "refresh_token": "refresh-1", "account_id": "acct-1"}
    (auth := folder / "auth.json").write_text(json.dumps({"tokens": tokens}))
    return auth


@asynccontextmanager
async def _gateway(seen: list[str]) -> AsyncGenerator[int]:
    """Serve `/models` over plain HTTP on loopback, recording each request head."""

    async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        seen.append((await reader.read(65536)).decode(errors="replace"))
        head = f"HTTP/1.1 200 OK\r\nContent-Length: {len(_MODELS)}\r\nConnection: close\r\n\r\n"
        writer.write(head.encode() + _MODELS)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(answer, "127.0.0.1", 0)
    async with server:
        yield server.sockets[0].getsockname()[1]


def test_sign_in_follows_codex_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    assert not check_provider_status("openai-codex").signed_in
    default = _sign_in(tmp_path / "user" / ".codex")
    assert check_provider_status("openai-codex").source == str(default)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    assert not check_provider_status("openai-codex").signed_in
    custom = _sign_in(tmp_path / "codex", access="access-2")
    assert check_provider_status("openai-codex").source == str(custom)
    assert codex_provider(None).credentials.access_token == "access-2"


_GATEWAYS = (
    "https://gateway.example/backend-api/codex",
    "http://127.0.0.1:8080/backend-api/codex",
    "http://[::1]:8080/codex",
    "http://localhost/codex",
)
_REFUSED = (
    "http://gateway.example/codex",
    "http://10.0.0.1/codex",
    "ftp://127.0.0.1/codex",
    "https:///codex",
    "http://127.0.0.1:99999/codex",
)


@pytest.mark.parametrize("url", [*_GATEWAYS, *_REFUSED])
def test_backend_url_must_be_https_or_loopback_http(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PY_OPENAI_CODEX_BASE_URL", url)
    if url in _GATEWAYS:
        assert PySettings().openai_codex_base_url == url
    else:
        with pytest.raises(ValidationError, match="openai_codex_base_url"):
            PySettings()
    monkeypatch.setenv("PY_OPENAI_CODEX_BASE_URL", " ")
    assert PySettings().openai_codex_base_url is None


def test_a_configured_backend_carries_every_codex_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = "https://gateway.example/backend-api/codex"
    fast = {"chatgpt:gpt-5.4": {"service_tier": "fast"}}
    fast_default = PySettings(workspace=tmp_path, model_overrides=fast)
    with pytest.raises(UserError, match="codex login"):
        resolve_model("openai-codex:gpt-5.4", py_settings=fast_default)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    gateway = PySettings(workspace=tmp_path, openai_codex_base_url=url, model_overrides=fast)
    with pytest.raises(UserError, match="codex login"):
        resolve_model("openai-codex:gpt-5.2-codex", py_settings=gateway)
    _sign_in(tmp_path / "codex")
    for name in ("gpt-6.3-astra", "gpt-5.4", "gpt-5.2-codex"):
        model = resolve_model(f"openai-codex:{name}", py_settings=gateway)
        assert isinstance(model, OpenAICodexModel)
        assert model.base_url.rstrip("/") == url
        if name == "gpt-5.4":
            assert model.settings == {"openai_service_tier": "priority"}
    default = PySettings(workspace=tmp_path)
    assert resolve_model("openai-codex:gpt-5.2-codex", py_settings=default) == (
        "openai-codex:gpt-5.2-codex"
    )


async def test_loopback_gateway_gets_signed_requests_over_plain_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    _sign_in(tmp_path / "codex")
    seen: list[str] = []
    async with _gateway(seen) as port:
        url = f"http://127.0.0.1:{port}/backend-api/codex"
        models = await discover_openai_codex_models(
            PySettings(openai_codex_base_url=url).openai_codex_base_url
        )
    assert [model.id for model in models] == ["gpt-gateway"]
    head = seen[0].lower()
    assert head.startswith("get /backend-api/codex/models?")
    assert "authorization: bearer access-1" in head
    assert "chatgpt-account-id: acct-1" in head


async def test_only_the_gateway_origin_skips_tls() -> None:
    seen: list[str] = []
    async with _gateway(seen) as port:
        transport = LoopbackHttp(("127.0.0.1", port))
        async with httpx2.AsyncClient(transport=transport, timeout=5) as client:
            assert (await client.get(f"https://127.0.0.1:{port}/signed")).status_code == 200
            assert (await client.get(f"http://127.0.0.1:{port}/plain")).status_code == 200
        other = LoopbackHttp(("127.0.0.1", port + 1))
        async with httpx2.AsyncClient(transport=other, timeout=5) as client:
            with pytest.raises(httpx2.ConnectError):
                await client.get(f"https://127.0.0.1:{port}/elsewhere")
    assert [head.split(" ")[1] for head in seen[:2]] == ["/signed", "/plain"]
    assert not seen[2].startswith("GET")
