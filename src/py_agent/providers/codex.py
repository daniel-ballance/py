"""ChatGPT subscription requests sent to the configured Codex backend or gateway."""

from pathlib import Path

import httpx2
lazy from pydantic_ai.providers.openai_codex import OpenAICodexProvider

from py_agent.config.paths import resolve_codex_home
lazy from py_agent._shims.pydantic_ai_slim.codex_loopback import loopback_codex_client


def codex_auth_file() -> Path:
    """Return the Codex CLI's `auth.json`, honouring `CODEX_HOME` as Pydantic AI does."""
    return resolve_codex_home() / "auth.json"


def codex_provider(base_url: str | None) -> OpenAICodexProvider:
    """Read Codex CLI credentials read-only and send them to `base_url`, else to ChatGPT.

    `base_url` is validated by `PySettings`: HTTPS anywhere, or plain HTTP on loopback only.
    """
    if base_url is None:
        return OpenAICodexProvider()
    if httpx2.URL(base_url).scheme == "https":
        return OpenAICodexProvider(base_url=base_url)
    signed, client = loopback_codex_client(base_url)
    return OpenAICodexProvider(base_url=signed, http_client=client)
