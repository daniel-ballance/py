"""User-owned directory decisions made before loading any project resources."""

import json
import sys
from collections.abc import Callable
from enum import Enum, auto
from pathlib import Path
from tempfile import NamedTemporaryFile

from py_agent.config.paths import resolve_py_home

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


class TrustChoice(Enum):
    TRUST = auto()
    PARENT = auto()
    SESSION = auto()
    DENY = auto()
    SKIP = auto()
    FORGET = auto()


type TrustPrompt = Callable[[Path, tuple[str, ...]], TrustChoice | None]


def project_resources(workspace: Path) -> tuple[str, ...]:
    """Only settings and resource roots warrant a prompt, never Py's own state."""
    roots = [".agents/skills"]
    found: list[str] = []
    if workspace / ".py" != resolve_py_home():
        if (workspace / ".py/config.toml").is_file():
            found.append(".py/config.toml")
        roots.extend((".py/plugins", ".py/agents", ".py/skills"))
    return (*found, *(root for root in roots if (workspace / root).is_dir()))


def trust_decisions() -> dict[str, bool]:
    """Read without creating directories, and reject ambiguous values."""
    path = resolve_py_home() / "trust.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as exc:
        msg = f"Invalid project trust file {path}: {exc}"
        raise ValueError(msg) from exc
    if not isinstance(data, dict) or any(
        not Path(key).is_absolute() or not isinstance(value, bool) for key, value in data.items()
    ):
        msg = f"Expected absolute folder paths and boolean decisions in {path}."
        raise ValueError(msg)
    return data


def saved_trust(workspace: Path) -> tuple[Path, bool] | None:
    decisions = trust_decisions()
    folder = workspace.expanduser().resolve()
    for ancestor in (folder, *folder.parents):
        if str(ancestor) in decisions:
            return ancestor, decisions[str(ancestor)]
    return None


def _save_decision(folder: Path, choice: TrustChoice) -> None:
    home = resolve_py_home()
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (home / "trust.lock").open("a+b") as lock:
        if sys.platform == "win32":
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        decisions = trust_decisions()
        decisions.pop(str(folder), None)
        if choice is TrustChoice.PARENT:
            decisions[str(folder.parent)] = True
        elif choice is not TrustChoice.FORGET:
            decisions[str(folder)] = choice is TrustChoice.TRUST
        with NamedTemporaryFile(dir=home, delete_on_close=False) as temp:
            temp.write((json.dumps(decisions, indent=2, sort_keys=True) + "\n").encode())
            temp.close()
            Path(temp.name).replace(home / "trust.json")


def apply_trust_choice(workspace: Path, choice: TrustChoice | None) -> bool:
    """Return consent for this startup and persist only explicit folder decisions."""
    if choice in (TrustChoice.TRUST, TrustChoice.PARENT, TrustChoice.DENY, TrustChoice.FORGET):
        _save_decision(workspace.expanduser().resolve(), choice)
    return choice in (TrustChoice.TRUST, TrustChoice.PARENT, TrustChoice.SESSION)


def resolve_project_trust(
    workspace: Path,
    *,
    override: bool | None,
    default: object,
    prompt: TrustPrompt | None,
) -> bool:
    if override is not None:
        return override
    saved = saved_trust(workspace)
    if saved is not None:
        return saved[1]
    if default not in ("ask", "always", "never"):
        msg = 'Global default_project_trust must be "ask", "always" or "never".'
        raise ValueError(msg)
    if default != "ask":
        return default == "always"
    if prompt is None or not (resources := project_resources(workspace)):
        return False
    return apply_trust_choice(workspace, prompt(workspace, resources))
