"""Lightweight provider readiness checks and lazy import boundaries."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic_ai.exceptions import UserError

from py_agent._shims import optional_packages
from py_agent.config import PySettings
from py_agent.providers import (
    JsonCredentialStore,
    check_provider_status,
    discover_model_catalog,
    login_provider,
    resolve_model,
)
from py_agent.providers import registry as provider_registry


def test_readiness_and_cached_catalog_do_not_import_optional_sdks(tmp_path: Path) -> None:
    """Checking all providers and building the cached catalog must not load heavy SDKs."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    for name in ("claude", "agy"):
        exe = fake_bin / name
        exe.write_text("#!/bin/sh\n", encoding="utf-8")
        exe.chmod(0o755)
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / ".credentials.json").write_text("{}", encoding="utf-8")
    (tmp_path / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (tmp_path / ".gemini" / "antigravity-cli" / "auth.json").write_text("{}", encoding="utf-8")
    (tmp_path / ".codex").mkdir()
    (tmp_path / ".codex" / "auth.json").write_text("{}", encoding="utf-8")

    probe = """
import json, sys
from pathlib import Path
from py_agent.config import PySettings
from py_agent.providers import check_provider_status, discover_model_catalog

settings = PySettings(workspace=Path.cwd())
statuses = {
    prefix: {
        "installed": (st := check_provider_status(prefix, settings=settings)).installed,
        "signed_in": st.signed_in,
        "source": st.source,
        "error": st.error,
    }
    for prefix in ("openai-codex", "claude", "x", "google-ai")
}
catalog = [m.spec for m in discover_model_catalog(settings, include_unavailable=True)]
forbidden = [
    "acp",
    "acp.schema",
    "claude_agent_sdk",
    "fastmcp",
    "openai",
    "uvicorn",
    "py_agent.providers.google_ai.model",
    "py_agent.providers.google_ai.events",
    "py_agent.providers.claude.model",
    "py_agent.providers.x.model",
]
loaded = [name for name in forbidden if name in sys.modules]
print(json.dumps({"statuses": statuses, "catalog_count": len(catalog), "loaded": loaded}))
"""
    env = dict(os.environ)
    env["HOME"] = str(tmp_path)
    env["PY_HOME"] = str(tmp_path / ".py")
    env["CODEX_HOME"] = str(tmp_path / ".codex")
    env["PATH"] = f"{fake_bin}{os.pathsep}{env.get('PATH', '')}"
    env["PY_OFFLINE_MODELS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(proc.stdout)
    assert data["loaded"] == []
    assert data["statuses"]["openai-codex"]["signed_in"] is True
    assert data["statuses"]["claude"]["installed"] is True
    assert data["statuses"]["claude"]["signed_in"] is True
    assert data["statuses"]["claude"]["source"] == "system"
    assert data["statuses"]["google-ai"]["installed"] is True
    assert data["statuses"]["google-ai"]["signed_in"] is True
    assert data["statuses"]["google-ai"]["source"] == "system"
    assert data["statuses"]["x"]["installed"] is True
    assert data["catalog_count"] > 0


@pytest.mark.parametrize(
    ("prefix", "blocked_pkg", "model_ref"),
    [
        ("google-ai", "acp", "google-ai:gemini-4-neon"),
        ("claude", "claude_agent_sdk", "claude:claude-sonnet-4-6"),
        ("x", "openai", "x:grok-4.7"),
    ],
)
async def test_missing_extra_reports_not_installed_and_actionable_errors(
    prefix: str,
    blocked_pkg: str,
    model_ref: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_import(*_args: object, **_kwargs: object) -> object:
        msg = f"No module named {blocked_pkg!r}"
        raise ModuleNotFoundError(msg)

    builder_attr = {
        "google-ai": "build_google_ai_model",
        "claude": "build_claude_model",
        "x": "build_x_model",
    }[prefix]
    login_attr = {
        "google-ai": "google_ai_login",
        "claude": "claude_login",
        "x": "x_login",
    }[prefix]
    monkeypatch.setattr(provider_registry, builder_attr, fail_import)
    monkeypatch.setattr(provider_registry, login_attr, fail_import)
    monkeypatch.setitem(sys.modules, blocked_pkg, None)
    store = JsonCredentialStore(fallback_dir=tmp_path, use_keyring=False)
    status = check_provider_status(prefix, store=store)
    assert status.installed is False
    assert status.signed_in is False

    with pytest.raises(
        UserError, match=f"requires optional dependencies.*uv sync --extra {prefix}"
    ):
        resolve_model(model_ref)
    with pytest.raises(UserError, match=f"Missing `{prefix}` extra"):
        await login_provider(prefix, store=store)


@pytest.mark.parametrize(
    ("prefix", "model_ref"),
    [
        ("google-ai", "google-ai:gemini-4-neon"),
        ("claude", "claude:claude-sonnet-4-6"),
        ("x", "x:grok-4.7"),
    ],
)
async def test_broken_install_surfaces_underlying_import_error(
    prefix: str,
    model_ref: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(provider_registry, "_has_extra", lambda name: name == prefix)

    def broken_import(*_args: object, **_kwargs: object) -> object:
        msg = "cannot import name 'schema' from 'broken_pkg'"
        raise ImportError(msg)

    builder_attr = {
        "google-ai": "build_google_ai_model",
        "claude": "build_claude_model",
        "x": "build_x_model",
    }[prefix]
    login_attr = {
        "google-ai": "google_ai_login",
        "claude": "claude_login",
        "x": "x_login",
    }[prefix]
    monkeypatch.setattr(provider_registry, builder_attr, broken_import)
    monkeypatch.setattr(provider_registry, login_attr, broken_import)

    with pytest.raises(
        UserError,
        match=f"failed to import.*cannot import name 'schema'.*uv sync --extra {prefix}",
    ):
        resolve_model(model_ref)
    store = JsonCredentialStore(fallback_dir=tmp_path, use_keyring=False)
    with pytest.raises(
        UserError,
        match=f"failed to import.*cannot import name 'schema'.*uv sync --extra {prefix}",
    ):
        await login_provider(prefix, store=store)


def test_discover_model_catalog_respects_status_and_unavailable_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("py_agent.providers.catalog.configured_api_providers", frozenset)
    settings = PySettings(workspace=tmp_path, model="google-ai:gemini-4-neon", scoped_models=())
    monkeypatch.setitem(sys.modules, "acp", None)
    ready_only = discover_model_catalog(
        settings, subscriptions=frozenset({"google-ai"}), include_unavailable=False
    )
    assert [m.spec for m in ready_only] == ["google-ai:gemini-4-neon"]
    all_entries = discover_model_catalog(
        settings, subscriptions=frozenset({"google-ai"}), include_unavailable=True
    )
    google_entries = [m for m in all_entries if m.provider == "google-ai"]
    assert len(google_entries) > 1
    assert all(m.available is False for m in google_entries)


def test_has_top_level_package_probes_without_importing(monkeypatch: pytest.MonkeyPatch) -> None:
    assert optional_packages.has_top_level_package("definitely_missing_pkg_xyz_987") is False
    probe_mod = "colorsys"
    monkeypatch.delitem(sys.modules, probe_mod, raising=False)
    assert optional_packages.has_top_level_package(probe_mod) is True
    assert probe_mod not in sys.modules

    def broken_spec(_name: str) -> object:
        msg = "bad spec"
        raise ValueError(msg)

    monkeypatch.setattr(optional_packages, "find_spec", broken_spec)
    assert optional_packages.has_top_level_package(probe_mod) is False
