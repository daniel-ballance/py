"""Pydantic AI Provider for SpaceXSI / xAI Grok models via The X Subscription."""

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import httpx2
from pydantic_ai.profiles import ModelProfile

from py_agent._shims.pydantic_ai_slim.private import (
    OAuthCredentialsProvider,
    build_x_responses_profile,
    jwt_expires_at,
)
from py_agent.config import PySettings
from py_agent.providers.x.auth import (
    PROVIDER_NAME,
    StoredXCredentialSource,
    XCredentials,
    XCredentialSource,
    refresh_credentials,
)

if TYPE_CHECKING:
    from openai import AsyncOpenAI

_PROACTIVE_REFRESH_BUFFER = timedelta(seconds=30)


class XProvider(OAuthCredentialsProvider[XCredentials]):
    """OAuth-authenticated provider for SpaceXSI / xAI Grok subscription access."""

    @property
    def name(self) -> str:
        """Return provider prefix `x` distinct from metered `xai` API keys."""
        return PROVIDER_NAME

    @property
    def canonical_system(self) -> str:
        """Return canonical upstream family `xai` for history and pricing."""
        return "xai"

    @property
    def base_url(self) -> str:
        """Return the configured xAI Responses API base URL."""
        return self._base_url

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        """Layer xAI's /v1/responses wire dialect onto Pydantic AI's grok_model_profile."""
        return build_x_responses_profile(model_name)

    def __init__(
        self,
        credentials: XCredentials | None = None,
        *,
        credential_source: XCredentialSource | None = None,
        profile: str | None = None,
        settings: PySettings | None = None,
        openai_client: AsyncOpenAI | None = None,
    ) -> None:
        if openai_client is None and credentials is None and credential_source is None:
            credential_source = StoredXCredentialSource(profile=profile)
        cfg = settings or PySettings()
        self._settings = cfg
        self._base_url = cfg.x_base_url.rstrip("/")
        self._client_id = cfg.x_client_id
        super().__init__(
            credentials,
            credential_source=credential_source,
            openai_client=openai_client,
            http_client=None,
        )

    def _auth_headers(self, credentials: XCredentials) -> dict[str, str]:
        return {"Authorization": f"Bearer {credentials.access_token}"}

    def _is_stale(self) -> bool:
        expires_at = (
            jwt_expires_at(self.credentials.access_token) or self.credentials.expires_at_datetime
        )
        return (
            expires_at is not None and datetime.now(UTC) >= expires_at - _PROACTIVE_REFRESH_BUFFER
        )

    async def _refresh_grant(
        self,
        credentials: XCredentials,
        http_client: httpx2.AsyncClient,
    ) -> XCredentials:
        return await refresh_credentials(
            credentials,
            http_client=http_client,
            client_id=self._client_id,
            settings=self._settings,
        )
