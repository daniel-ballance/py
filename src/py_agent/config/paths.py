"""Canonical global `~/.py/` and bundled asset path resolution for Py."""

import hashlib
import os
import re
from pathlib import Path

DEFAULT_GLOBAL_CONFIG_PATH = Path.home() / ".py" / "config.toml"
_SLUG_CHARS = 48


def resolve_py_home() -> Path:
    """Return `$PY_HOME` if set, otherwise `~/.py`."""
    override = os.environ.get("PY_HOME", "").strip()
    if len(override) > 0:
        return Path(override).expanduser().resolve()
    return (Path.home() / ".py").resolve()


def resolve_codex_home() -> Path:
    """Return `$CODEX_HOME`, else `~/.codex`, where Codex and Pydantic AI read `auth.json`."""
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")


def workspace_state_dir(workspace: Path) -> Path:
    """Return `$PY_HOME/sessions/<slug>-<hash>/`, which holds one workspace's sessions and plans.

    The slug keeps the end of the resolved path readable and the hash keeps paths that share
    a slug apart, like Pi's `~/.pi/agent/sessions/<encoded cwd>/`.
    """
    resolved = workspace.expanduser().resolve()
    digest = hashlib.sha256(os.fsencode(resolved)).hexdigest()[:12]
    slug = re.sub(r"[^A-Za-z0-9._]+", "-", resolved.as_posix()).strip("-.")
    if len(slug) > _SLUG_CHARS:
        slug = slug[-_SLUG_CHARS:].partition("-")[2] or slug[-_SLUG_CHARS:]
    return resolve_py_home() / "sessions" / f"{slug.strip('-.') or 'root'}-{digest}"


def resolve_legacy_xdg_config_dir(app_name: str = "py") -> Path:
    """Return legacy `$XDG_CONFIG_HOME/<app_name>` or `~/.config/<app_name>`."""
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if len(xdg) > 0 else Path.home() / ".config"
    return (base / app_name).resolve()


def resolve_user_config_dir(app_name: str = "py") -> Path:
    """Return `~/.py` for Py or legacy `$XDG_CONFIG_HOME/<app_name>` for other apps."""
    if app_name == "py":
        return resolve_py_home()
    return resolve_legacy_xdg_config_dir(app_name)


def bundled_skills_dir() -> Path:
    """Return the package directory shipping Py's built-in skills (such as `py`)."""
    return Path(__file__).resolve().parent.parent / "plugins" / "bundled_skills"


PY_GITIGNORE_CONTENT = "sessions.db*\nplans.db*\n*.db-wal\n*.db-shm\n"


def ensure_database_directory(db_path: Path) -> None:
    """Create Py state directories with the default database exclusions."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    gitignore = db_path.parent / ".gitignore"
    if db_path.parent.name == ".py" and not gitignore.exists():
        gitignore.write_text(PY_GITIGNORE_CONTENT, encoding="utf-8")
