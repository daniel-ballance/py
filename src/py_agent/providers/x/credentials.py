"""Typed credential models, storage source, and refresh helper for The X Subscription."""

import time
from dataclasses import KW_ONLY, dataclass, field
from datetime import UTC, datetime
from typing import Annotated, Protocol

import anyio
import httpx2
from pydantic import Field, TypeAdapter, ValidationError
from pydantic_ai.exceptions import UserError

from py_agent._shims.pydantic_ai_private import (
    CredentialsRefreshError,
    OAuthCredentialSource,
    jwt_claims,
    post_token_request,
)
from py_agent.config import PySettings
from py_agent.providers._storage import JsonCredentialStore

PROVIDER_NAME = "x"
DEFAULT_AUTH_SCHEME = "Bearer"


def account_name(profile: str | None = None) -> str:
    """Return credential storage key (`x` or `x@<profile>`)."""
    return f"{PROVIDER_NAME}@{profile}" if profile is not None and len(profile) > 0 else "x"


@dataclass(frozen=True, kw_only=True)
class XDeviceAuthorization:
    """RFC 8628 device authorization challenge."""

    device_code: Annotated[str, Field(min_length=1)] = field(repr=False)
    user_code: Annotated[str, Field(min_length=1)]
    verification_uri: Annotated[str, Field(min_length=1)]
    verification_uri_complete: str | None = None
    expires_in: Annotated[int, Field(strict=True, gt=0)] = 600
    interval: Annotated[int, Field(strict=True, gt=0)] = 5


@dataclass
class XCredentials:
    """OAuth credentials for The X Subscription with tokens excluded from repr."""

    _: KW_ONLY
    access_token: str = field(repr=False)
    refresh_token: str = field(repr=False)
    id_token: str | None = field(default=None, repr=False)
    account_id: str | None = None
    token_type: str = DEFAULT_AUTH_SCHEME
    scope: str | None = None
    expires_at: float | None = None

    @property
    def expires_at_datetime(self) -> datetime | None:
        """Convert expires_at epoch seconds to UTC datetime."""
        if self.expires_at is None:
            return None
        return datetime.fromtimestamp(self.expires_at, tz=UTC)

    def to_dict(self) -> dict[str, object]:
        """Serialize credentials into a JSON-compatible dictionary."""
        return _credentials_ta.dump_python(self, mode="json")

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> XCredentials:
        """Validate a dictionary into XCredentials."""
        try:
            return _credentials_ta.validate_python(data)
        except ValidationError as exc:
            msg = f"Stored `{PROVIDER_NAME}` credentials are malformed. Run `py login x`."
            raise UserError(msg) from exc


class XCredentialSource(OAuthCredentialSource[XCredentials], Protocol):
    """Storage interface for loading and saving XCredentials."""


@dataclass
class TokenResponse:
    """Validated OAuth 2.0 token endpoint payload."""

    access_token: Annotated[str, Field(min_length=1)]
    refresh_token: str | None = None
    id_token: str | None = None
    token_type: str = DEFAULT_AUTH_SCHEME
    scope: str | None = None
    expires_in: int | None = None


@dataclass
class _JwtAccountClaims:
    sub: str | None = None
    account_id: str | None = None


_credentials_ta = TypeAdapter(XCredentials)
_token_response_ta = TypeAdapter(TokenResponse)
_jwt_account_ta = TypeAdapter(_JwtAccountClaims)


def _account_id_from_token(token: str | None) -> str | None:
    if token is None or len(token) == 0:
        return None
    claims = jwt_claims(token, _jwt_account_ta)
    if claims is None:
        return None
    return claims.account_id or claims.sub


def credentials_from_token_response(
    data: TokenResponse,
    *,
    fallback_refresh_token: str | None = None,
) -> XCredentials:
    """Convert a TokenResponse into XCredentials, preserving refresh_token."""
    refresh_token = data.refresh_token or fallback_refresh_token
    if refresh_token is None or len(refresh_token) == 0:
        msg = "Token endpoint response omitted `refresh_token`."
        raise CredentialsRefreshError(msg, PROVIDER_NAME)
    expires_at = (time.time() + data.expires_in) if data.expires_in is not None else None
    account_id = _account_id_from_token(data.id_token) or _account_id_from_token(data.access_token)
    return XCredentials(
        access_token=data.access_token,
        refresh_token=refresh_token,
        id_token=data.id_token,
        account_id=account_id,
        token_type=data.token_type,
        scope=data.scope,
        expires_at=expires_at,
    )


async def refresh_credentials(
    credentials: XCredentials,
    *,
    http_client: httpx2.AsyncClient | None = None,
    client_id: str | None = None,
    token_url: str | None = None,
    settings: PySettings | None = None,
) -> XCredentials:
    """Exchange credentials.refresh_token for fresh XCredentials."""
    cfg = settings or PySettings()
    resolved_token_url = token_url or f"{cfg.x_auth_url.rstrip('/')}/oauth2/token"
    resolved_client_id = client_id or cfg.x_client_id
    data = await post_token_request(
        resolved_token_url,
        {
            "grant_type": "refresh_token",
            "refresh_token": credentials.refresh_token,
            "client_id": resolved_client_id,
        },
        _token_response_ta,
        provider_name=PROVIDER_NAME,
        http_client=http_client,
    )
    return credentials_from_token_response(data, fallback_refresh_token=credentials.refresh_token)


class StoredXCredentialSource:
    """OAuthCredentialSource backed by Py's JsonCredentialStore (with Ara fallback)."""

    def __init__(
        self,
        *,
        profile: str | None = None,
        store: JsonCredentialStore | None = None,
    ) -> None:
        self._account = account_name(profile)
        self._store = store or JsonCredentialStore()

    @property
    def account(self) -> str:
        """Return the account key stored in JsonCredentialStore."""
        return self._account

    async def load(self) -> XCredentials:
        """Load stored XCredentials asynchronously."""
        try:
            creds = await anyio.to_thread.run_sync(
                self._store.load_model, self._account, _credentials_ta
            )
        except ValidationError as exc:
            msg = f"Stored `{PROVIDER_NAME}` credentials are malformed. Run `py login x`."
            raise UserError(msg) from exc
        if creds is None:
            msg = f"Not signed in to `{self._account}`. Run `py login {self._account}` first."
            raise UserError(msg)
        return creds

    async def save(self, credentials: XCredentials) -> None:
        """Save rotated XCredentials asynchronously."""
        await anyio.to_thread.run_sync(
            self._store.save_model, self._account, credentials, _credentials_ta
        )
