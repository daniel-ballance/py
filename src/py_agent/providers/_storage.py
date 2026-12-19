"""Private JSON credential storage for Py subscription providers (keyring + 0600 file fallback)."""

import json
import os
from pathlib import Path

from pydantic import TypeAdapter
lazy import keyring
lazy from keyring.errors import KeyringError

from py_agent.config import (
    resolve_legacy_xdg_config_dir,
    resolve_py_home,
    resolve_user_config_dir,
)

KEYRING_SERVICE = "py"
FALLBACK_KEYRING_SERVICE = "ara"
PRIVATE_FILE_MODE = 0o600


def _write_private_file(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, PRIVATE_FILE_MODE)
    try:
        os.write(fd, payload.encode("utf-8"))
    finally:
        os.close(fd)
    tmp_path.replace(path)


def _keyring_get(service: str, account: str) -> str | None:
    try:
        return keyring.get_password(service, account)
    except ImportError:
        return None
    except KeyringError, RuntimeError:
        return None


def _keyring_set(service: str, account: str, value: str) -> bool:
    try:
        keyring.set_password(service, account, value)
    except ImportError:
        return False
    except KeyringError, RuntimeError:
        return False
    return True


def _keyring_delete(service: str, account: str) -> None:
    try:
        keyring.delete_password(service, account)
    except ImportError:
        return
    except KeyringError, RuntimeError:
        return


class JsonCredentialStore:
    """Persist JSON credential payloads keyed by account with seamless Ara read fallback."""

    def __init__(
        self,
        *,
        fallback_dir: Path | None = None,
        legacy_dir: Path | None = None,
        use_keyring: bool = True,
    ) -> None:
        self._fallback_dir = fallback_dir
        self._legacy_dir = legacy_dir
        self._use_keyring = use_keyring

    def _primary_path(self, account: str) -> Path:
        base = self._fallback_dir if self._fallback_dir is not None else resolve_py_home() / "auth"
        safe = account.replace("/", "%2F")
        return base / f"credentials-{safe}.json"

    def _legacy_paths(self, account: str) -> tuple[Path, ...]:
        if self._fallback_dir is not None and self._legacy_dir is None:
            return ()
        safe = account.replace("/", "%2F")
        if self._legacy_dir is not None:
            return (self._legacy_dir / f"credentials-{safe}.json",)
        return (
            resolve_legacy_xdg_config_dir("py") / f"credentials-{safe}.json",
            resolve_user_config_dir("ara") / f"credentials-{safe}.json",
        )

    def load_raw(self, account: str) -> str | None:
        """Load raw JSON from `~/.py/auth/`, falling back to legacy `~/.config/py` and Ara."""
        if self._use_keyring:
            for service in (KEYRING_SERVICE, FALLBACK_KEYRING_SERVICE):
                secret = _keyring_get(service, account)
                if secret is not None and len(secret) > 0:
                    return secret
        for candidate in (self._primary_path(account), *self._legacy_paths(account)):
            if candidate.is_file():
                text = candidate.read_text(encoding="utf-8")
                if len(text) > 0:
                    return text
        return None

    def save_raw(self, account: str, payload: str) -> None:
        """Persist raw JSON payload to OS keyring or owner-only 0600 JSON file."""
        primary = self._primary_path(account)
        if self._use_keyring and _keyring_set(KEYRING_SERVICE, account, payload):
            primary.unlink(missing_ok=True)
            return
        _write_private_file(primary, payload)

    def load_model[T](self, account: str, adapter: TypeAdapter[T]) -> T | None:
        """Load and validate a typed Pydantic credential model."""
        raw = self.load_raw(account)
        if raw is None:
            return None
        return adapter.validate_json(raw)

    def save_model[T](self, account: str, value: T, adapter: TypeAdapter[T]) -> None:
        """Serialize and store a typed Pydantic credential model."""
        payload = adapter.dump_json(value, indent=2).decode("utf-8")
        self.save_raw(account, payload)

    def delete(self, account: str) -> None:
        """Delete stored Py credentials for account."""
        if self._use_keyring:
            _keyring_delete(KEYRING_SERVICE, account)
        self._primary_path(account).unlink(missing_ok=True)

    def has(self, account: str) -> bool:
        """Return True if valid JSON credentials exist for account."""
        raw = self.load_raw(account)
        if raw is None:
            return False
        try:
            data = json.loads(raw)
        except ValueError:
            return False
        return isinstance(data, dict)

    def save_json(self, account: str, data: dict[str, object]) -> None:
        """Serialize and store a plain JSON object."""
        self.save_raw(account, json.dumps(data, indent=2))
