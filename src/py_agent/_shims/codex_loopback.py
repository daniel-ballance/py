"""SHIM(pydantic-ai-slim): Carry a loopback Codex gateway's signed requests over plain HTTP.

`OpenAICodexProvider` injects ChatGPT credentials only on HTTPS requests to its base URL's origin
and has no option for a plain-HTTP loopback gateway. The provider is therefore told the gateway's
`https://` spelling, and a transport sends exactly those requests over HTTP instead.

Remove when: review-by: 2027-06-01
"""

import httpx2
from pydantic_ai.models import create_async_httpx2_client


class LoopbackHttp(httpx2.AsyncBaseTransport):
    """Send a loopback gateway's requests without TLS; they never leave this machine."""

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


def loopback_codex_client(base_url: str) -> tuple[str, httpx2.AsyncClient]:
    """Return the `https://` base URL to give the provider and the client that undoes it."""
    signed = httpx2.URL(base_url).copy_with(scheme="https", port=httpx2.URL(base_url).port or 80)
    client = create_async_httpx2_client(transport=LoopbackHttp((signed.host, signed.port)))
    return str(signed), client
