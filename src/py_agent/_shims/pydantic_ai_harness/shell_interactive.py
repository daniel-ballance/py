"""SHIM(pydantic-ai-harness): Allow `ssh` and `sudo` when they cannot ask for input.

Shell refuses every command that starts with `ssh` or `sudo`. Accept only the openings below,
where the program itself promises never to prompt, and tell the model about them otherwise. Like
the upstream check this looks at how a command starts. It prevents mistakes and is not a security
boundary, so it does not parse shell syntax: any quoting before the host keeps a command refused.

- `sudo -n <command>`, unless that command is itself interactive
- `ssh -o BatchMode=yes <host> ...`, with other plain options before the host
- `ssh -G <host>`, which only prints configuration

Drop this once Shell accepts these forms itself.

Remove when: review-by: 2027-06-01
"""

import re

from pydantic_ai_harness.shell._policy import is_interactive_command

NON_INTERACTIVE_HINT = (
    "Start with `ssh -o BatchMode=yes <host> <command>` or `sudo -n <command>`, which fail "
    "instead of asking for input."
)
_SUDO = re.compile(r"(?:sudo[ \t]+-n[ \t]+)+")
_SSH_CONFIG = re.compile(r"ssh[ \t]+-G[ \t]+\w")
_SSH = re.compile(
    r"ssh(?P<options>(?:[ \t]+(?:-[46aCkqTvx]+|-[Filop][ \t]*[\w@%+=:,./~][\w@%+=:,./~-]*))+)"
    r"[ \t]+[\w\[]"
)
_BATCH_MODE = re.compile(r"[ \t]-o[ \t]*BatchMode=(\w+)", re.IGNORECASE)


def cannot_prompt(command: str) -> bool:
    """Tell whether a command opens with a form of ssh or sudo that never asks for input."""
    text = command.strip()
    unprompted = _SUDO.match(text)
    if unprompted is not None:
        text = text[unprompted.end() :]
        if not is_interactive_command(text):
            return True
    if _SSH_CONFIG.match(text):
        return True
    ssh = _SSH.match(text)
    mode = _BATCH_MODE.search(ssh["options"]) if ssh else None
    return mode is not None and mode[1].lower() == "yes"
