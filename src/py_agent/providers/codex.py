"""ChatGPT subscription requests sent to the configured Codex backend or gateway."""

from pathlib import Path

import httpx2
from pydantic_ai.models import create_async_httpx2_client
lazy from pydantic_ai.providers.openai_codex import OpenAICodexProvider

from py_agent.config.paths import resolve_codex_home


def codex_auth_file() -> Path:
    """Return the Codex CLI's `auth.json`, honouring `CODEX_HOME` as Pydantic AI does."""
    return resolve_codex_home() / "auth.json"


class LoopbackHttp(httpx2.AsyncBaseTransport):
    """Send a loopback gateway's requests without TLS; they never leave this machine.

    Pydantic AI signs only HTTPS requests to its base URL's origin, so the provider is given
    the gateway's `https://` spelling and this transport carries those requests over HTTP.
    """

    def __init__(self, origin: tuple[str, int | None]) -> None:
        self._origin = origin
        self._inner = httpx2.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        url = request.url
        if url.scheme == "https" and (url.host, url.port) == self._origin:
            request = httpx2.Request(
                request.method,
                url.copy_with(scheme="http"),
                headers=request.headers,
                stream=request.stream,
                extensions=request.extensions,
            )
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


def codex_provider(base_url: str | None) -> OpenAICodexProvider:
    """Read Codex CLI credentials read-only and send them to `base_url`, else to ChatGPT.

    `base_url` is validated by `PySettings`: HTTPS anywhere, or plain HTTP on loopback only.
    """
    if base_url is None:
        return OpenAICodexProvider()
    url = httpx2.URL(base_url)
    if url.scheme == "https":
        return OpenAICodexProvider(base_url=base_url)
    signed = url.copy_with(scheme="https", port=url.port or 80)
    client = create_async_httpx2_client(transport=LoopbackHttp((signed.host, signed.port)))
    return OpenAICodexProvider(base_url=str(signed), http_client=client)
