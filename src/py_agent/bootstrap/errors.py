"""How a failed `py` command explains itself on stderr."""

from pydantic import ValidationError

_CONTROLS = frozenset({"keybindings", "steering_mode", "follow_up_mode"})


def describe_failure(exc: Exception) -> str:
    """Name each control setting that failed validation; repeat any other error as raised."""
    if isinstance(exc, ValidationError) and exc.title == "PySettings":
        issues = exc.errors(include_input=False, include_url=False)
        if all(e["loc"] and e["loc"][0] in _CONTROLS for e in issues):
            return "\n".join(
                f"{e['loc'][0]}: {e['msg'].removeprefix('Value error, ')}" for e in issues
            )
    return str(exc)
