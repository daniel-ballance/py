"""RFC 8628 OAuth 2.0 Device Code flow for SpaceXSI / xAI (The X Subscription)."""

import contextlib
import webbrowser
from dataclasses import dataclass
from time import monotonic

import anyio
import httpx2
from pydantic import TypeAdapter, ValidationError
from pydantic_ai.exceptions import UserError

from py_agent.config import PySettings
from py_agent.providers._common import managed_async_http_client
from py_agent.providers._storage import JsonCredentialStore
from py_agent.providers.x.credentials import (
    PROVIDER_NAME,
    StoredXCredentialSource,
    TokenResponse,
    XCredentials,
    XCredentialSource,
    XDeviceAuthorization,
    account_name,
    credentials_from_token_response,
    refresh_credentials,
)

HTTP_OK = 200
HTTP_ERROR_STATUS = 400
SLOW_DOWN_INCREMENT_SECONDS = 5


@dataclass
class _OidcDiscovery:
    device_authorization_endpoint: str | None = None
    token_endpoint: str | None = None


@dataclass
class _OAuthError:
    error: str
    error_description: str | None = None


_discovery_ta = TypeAdapter(_OidcDiscovery)
_device_response_ta: TypeAdapter[XDeviceAuthorization | _OAuthError] = TypeAdapter(
    XDeviceAuthorization | _OAuthError
)
_token_poll_ta: TypeAdapter[TokenResponse | _OAuthError] = TypeAdapter(TokenResponse | _OAuthError)


def _raise_poll_error(result: _OAuthError) -> None:
    if result.error == "expired_token":
        msg = "The X login code expired before authorization completed. Try again."
        raise UserError(msg)
    if result.error == "access_denied":
        msg = "The X login was cancelled or denied."
        raise UserError(msg)
    detail = result.error_description or result.error
    msg = f"xAI OAuth login failed: {detail}"
    raise UserError(msg)


class XOAuthFlow:
    """RFC 8628 OAuth 2.0 Device Authorization flow for SpaceXSI / xAI."""

    def __init__(
        self,
        *,
        settings: PySettings | None = None,
        client_id: str | None = None,
        scope: str | None = None,
        issuer: str | None = None,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        cfg = settings or PySettings()
        self._client_id = (client_id or cfg.x_client_id).strip()
        if len(self._client_id) == 0:
            msg = "`client_id` must be a non-empty OAuth client ID."
            raise UserError(msg)
        self._scope = scope if scope is not None else cfg.x_scope
        self._issuer = (issuer or cfg.x_auth_url).rstrip("/")
        self._device_url: str | None = None
        self._token_url: str | None = None
        self._http_client = http_client
        self._authorization: tuple[XDeviceAuthorization, float] | None = None

    @property
    def token_url(self) -> str:
        """Return the resolved OAuth token endpoint URL."""
        return self._token_url or f"{self._issuer}/oauth2/token"

    async def _discover_endpoints(self, client: httpx2.AsyncClient) -> tuple[str, str]:
        if self._device_url is not None and self._token_url is not None:
            return self._device_url, self._token_url
        device_url = self._device_url or f"{self._issuer}/oauth2/device/code"
        token_url = self._token_url or f"{self._issuer}/oauth2/token"
        with contextlib.suppress(httpx2.HTTPError, ValidationError, ValueError):
            resp = await client.get(
                f"{self._issuer}/.well-known/openid-configuration",
                headers={"Accept": "application/json"},
            )
            if resp.status_code == HTTP_OK:
                meta = _discovery_ta.validate_json(resp.content)
                if self._device_url is None and meta.device_authorization_endpoint is not None:
                    device_url = meta.device_authorization_endpoint
                if self._token_url is None and meta.token_endpoint is not None:
                    token_url = meta.token_endpoint
        self._device_url = device_url
        self._token_url = token_url
        return device_url, token_url

    async def start(self) -> XDeviceAuthorization:
        """Request a device-code challenge from xAI's authorization server."""
        self._authorization = None
        async with managed_async_http_client(self._http_client) as client:
            device_url, _ = await self._discover_endpoints(client)
            response = await client.post(
                device_url,
                data={"client_id": self._client_id, "scope": self._scope},
                headers={"Accept": "application/json"},
            )
        received_at = monotonic()
        if response.status_code >= HTTP_ERROR_STATUS:
            msg = (
                f"xAI device authorization failed (HTTP {response.status_code}): "
                f"{response.text[:200]}"
            )
            raise UserError(msg)
        try:
            result = _device_response_ta.validate_json(response.content)
        except ValidationError as exc:
            msg = "xAI returned an invalid device authorization response."
            raise UserError(msg) from exc
        if isinstance(result, _OAuthError):
            detail = result.error_description or result.error
            msg = f"xAI device authorization failed: {detail}"
            raise UserError(msg)
        self._authorization = (result, received_at + result.expires_in)
        return result

    async def _poll_once(
        self,
        client: httpx2.AsyncClient,
        device_code: str,
    ) -> TokenResponse | _OAuthError:
        response = await client.post(
            self.token_url,
            data={
                "client_id": self._client_id,
                "device_code": device_code,
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            },
            headers={"Accept": "application/json"},
        )
        try:
            return _token_poll_ta.validate_json(response.content)
        except ValidationError as exc:
            msg = f"xAI token endpoint returned an invalid response (HTTP {response.status_code})."
            raise UserError(msg) from exc

    async def _poll_until_authorized(
        self,
        client: httpx2.AsyncClient,
        challenge: XDeviceAuthorization,
    ) -> XCredentials:
        interval = challenge.interval
        while True:
            await anyio.sleep(interval)
            result = await self._poll_once(client, challenge.device_code)
            if isinstance(result, TokenResponse):
                return credentials_from_token_response(result)
            if result.error == "authorization_pending":
                continue
            if result.error == "slow_down":
                interval += SLOW_DOWN_INCREMENT_SECONDS
                continue
            _raise_poll_error(result)

    async def wait_for_authorization(self) -> XCredentials:
        """Poll the token endpoint until approved, denied, or expired."""
        if self._authorization is None:
            msg = "Call `start()` before `wait_for_authorization()`."
            raise UserError(msg)
        challenge, deadline = self._authorization
        self._authorization = None
        try:
            with anyio.fail_after(max(0.0, deadline - monotonic())):
                async with managed_async_http_client(self._http_client) as client:
                    return await self._poll_until_authorized(client, challenge)
        except TimeoutError:
            msg = "The X login code expired before authorization completed. Try again."
            raise UserError(msg) from None


async def login_interactive(
    *,
    profile: str | None = None,
    store: JsonCredentialStore | None = None,
    settings: PySettings | None = None,
    open_browser_tab: bool = True,
) -> str:
    """Run the interactive RFC 8628 device-code login flow and persist XCredentials."""
    target = account_name(profile)
    flow = XOAuthFlow(settings=settings)
    challenge = await flow.start()
    url = challenge.verification_uri_complete or challenge.verification_uri
    if open_browser_tab:
        with contextlib.suppress(OSError, webbrowser.Error):
            webbrowser.open(url)
    creds = await flow.wait_for_authorization()
    source = StoredXCredentialSource(profile=profile, store=store)
    await source.save(creds)
    return f"Signed in to {target} (The X Subscription)."


__all__ = [
    "PROVIDER_NAME",
    "StoredXCredentialSource",
    "XCredentialSource",
    "XCredentials",
    "XDeviceAuthorization",
    "XOAuthFlow",
    "account_name",
    "login_interactive",
    "refresh_credentials",
]
