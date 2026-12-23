"""SHIM(pydantic-ai-harness): Allow explicitly non-interactive `ssh` and `sudo -n` commands.

`pydantic_ai_harness.shell._policy.is_interactive_command()` uses broad prefix regexes
(`^ssh` and `^sudo`) that reject explicitly non-interactive invocations such as
`ssh -T -o BatchMode=yes user@host 'cmd'`, `ssh -o BatchMode=yes user@host bash -s <<'EOF'`,
`ssh -G host`, and `sudo -n <cmd>`, while only inspecting the start of the command string.
This shim refines interactive-command classification without enabling `allow_interactive=True`
globally: it permits explicitly non-interactive `ssh` and `sudo -n` invocations, keeps bare
`ssh`, `sudo` without `-n`, editors, pagers, and chains containing any interactive command
blocked, and preserves upstream `ShellToolset` checks, `Permissions` rules, and timeouts.

Retire this shim (along with `shell_quotes.py`, `shell_lexer.py`, `shell_commands.py`, and
`shell_options.py`) when upstream `pydantic-ai-harness` classifies non-interactive `ssh` and
`sudo -n` commands natively in `shell._policy.is_interactive_command`.

Remove when: review-by: 2027-06-01
"""

import posixpath
from collections.abc import Sequence

from pydantic_ai_harness.shell._policy import (
    is_interactive_command as upstream_is_interactive_command,
)

from py_agent._shims.pydantic_ai_harness.shell_commands import (
    SimpleCommand,
    parse_shell_commands,
)
from py_agent._shims.pydantic_ai_harness.shell_lexer import MAX_LEX_DEPTH
from py_agent._shims.pydantic_ai_harness.shell_options import (
    OptionSpec,
    is_env_assignment,
    scan_options,
    unwrap_wrappers,
)

_ALWAYS_INTERACTIVE = frozenset(
    {
        "vi",
        "vim",
        "nano",
        "emacs",
        "less",
        "more",
        "top",
        "htop",
        "man",
        "passwd",
        "telnet",
        "ftp",
    }
)

_SSH_SPEC = OptionSpec(
    short_no_arg=frozenset("46AaCfGgKkMNnqsTtVvXxYy"),
    short_with_arg=frozenset("BbcDEeFIiJLlmOoPpQRSWw"),
)

_SUDO_SPEC = OptionSpec(
    short_no_arg=frozenset("ABbEeHiKklNnPSsVv"),
    short_with_arg=frozenset("CDghpRrTtUu"),
    long_no_arg=frozenset(
        {
            "--askpass",
            "--background",
            "--bell",
            "--edit",
            "--help",
            "--list",
            "--login",
            "--no-update",
            "--non-interactive",
            "--preserve-env",
            "--preserve-groups",
            "--remove-timestamp",
            "--reset-timestamp",
            "--shell",
            "--stdin",
            "--validate",
            "--version",
        }
    ),
    long_with_arg=frozenset(
        {
            "--chdir",
            "--chroot",
            "--close-from",
            "--command-timeout",
            "--group",
            "--host",
            "--other-user",
            "--prompt",
            "--role",
            "--type",
            "--user",
        }
    ),
    long_optional_eq=frozenset({"--preserve-env"}),
    optional_trailing_short=frozenset({"h"}),
)
_SUDO_INTERACTIVE_FLAGS = frozenset({"e", "A", "S", "--edit", "--askpass", "--stdin"})
_SUDO_STANDALONE_FLAGS = frozenset(
    {"v", "k", "K", "V", "--validate", "--reset-timestamp", "--remove-timestamp", "--version"}
)
_SUDO_LIST_FLAGS = frozenset({"l", "--list"})
_SUDO_SHELL_FLAGS = frozenset({"i", "s", "--login", "--shell"})


def _parse_ssh_option(option: str) -> tuple[str, str] | None:
    stripped = option.strip()
    if not stripped:
        return None
    if "=" in stripped:
        key, _, val = stripped.partition("=")
        key, val = key.strip().lower(), val.strip().lower()
        return (key, val) if key and val else None
    key, sep, val = stripped.partition(" ")
    if not sep:
        key, sep, val = stripped.partition("\t")
    val = val.strip().lower()
    return (key.lower(), val) if sep and key and val else None


def _ssh_option_states(
    flags: Sequence[tuple[str, str | None]],
) -> tuple[bool | None, str | None, bool]:
    """Return `(batch_mode, request_tty, force_tty)` using OpenSSH first-match-wins rules."""
    batch_mode: bool | None = None
    request_tty: str | None = None
    force_tty = False
    for flag, val in flags:
        if flag != "o" or val is None:
            continue
        parsed = _parse_ssh_option(val)
        if parsed is None:
            continue
        key, opt_val = parsed
        if key == "batchmode" and batch_mode is None:
            if opt_val in {"yes", "true"}:
                batch_mode = True
            elif opt_val in {"no", "false"}:
                batch_mode = False
        elif key == "requesttty":
            force_tty = force_tty or opt_val in {"yes", "true", "force"}
            if request_tty is None:
                request_tty = opt_val
    return batch_mode, request_tty, force_tty


def _has_nonempty_flag_value(flags: Sequence[tuple[str, str | None]], target: str) -> bool:
    return any(name == target and val is not None and bool(val.strip()) for name, val in flags)


def _is_interactive_ssh(args: Sequence[str], *, has_stdin_script: bool) -> bool:
    scan = scan_options(args, _SSH_SPEC)
    if scan is None:
        return True
    batch_mode, request_tty, force_tty = _ssh_option_states(scan.flags)
    flag_names = {name for name, _ in scan.flags}
    if "t" in flag_names or force_tty:
        return True
    if "V" in flag_names or _has_nonempty_flag_value(scan.flags, "Q"):
        return False
    destination = scan.rest[0] if scan.rest else ""
    if not destination.strip():
        return True
    if "G" in flag_names or _has_nonempty_flag_value(scan.flags, "O"):
        return False
    explicit_non_interactive = batch_mode is not False and (
        batch_mode is True or "T" in flag_names or request_tty in {"no", "false"}
    )
    has_work = (
        any(arg.strip() for arg in scan.rest[1:])
        or (has_stdin_script and "n" not in flag_names)
        or "N" in flag_names
        or _has_nonempty_flag_value(scan.flags, "W")
    )
    return not (explicit_non_interactive and has_work)


def _is_interactive_sudo(args: Sequence[str], *, has_stdin_script: bool, depth: int) -> bool:
    scan = scan_options(args, _SUDO_SPEC)
    if scan is None:
        return True
    names = {name for name, _ in scan.flags}
    if not (names & {"n", "--non-interactive"}) or bool(names & _SUDO_INTERACTIVE_FLAGS):
        return True
    rest = list(scan.rest)
    if not scan.saw_end_opts:
        while rest and is_env_assignment(rest[0]):
            rest.pop(0)
    if not rest:
        return not (names & (_SUDO_STANDALONE_FLAGS | _SUDO_LIST_FLAGS)) or bool(
            names & _SUDO_SHELL_FLAGS
        )
    if names & _SUDO_LIST_FLAGS:
        return False
    return _is_interactive_simple(
        SimpleCommand(tuple(rest), has_stdin_script=has_stdin_script), depth=depth + 1
    )


def _is_interactive_simple(cmd: SimpleCommand, *, depth: int) -> bool:
    if depth >= MAX_LEX_DEPTH:
        return True
    argv, force_interactive = unwrap_wrappers(
        cmd.argv, lambda sub: _is_interactive_command(sub, depth=depth + 1)
    )
    if force_interactive:
        return True
    if not argv:
        return False
    name = posixpath.basename(argv[0])
    if name == "ssh":
        return _is_interactive_ssh(argv[1:], has_stdin_script=cmd.has_stdin_script)
    if name == "sudo":
        return _is_interactive_sudo(argv[1:], has_stdin_script=cmd.has_stdin_script, depth=depth)
    return name in _ALWAYS_INTERACTIVE or upstream_is_interactive_command(
        " ".join((name, *argv[1:]))
    )


def _touches_ssh_or_sudo(commands: Sequence[SimpleCommand], depth: int) -> bool:
    for cmd in commands:
        argv, force = unwrap_wrappers(
            cmd.argv, lambda sub: _is_interactive_command(sub, depth=depth + 1)
        )
        if force or (argv and posixpath.basename(argv[0]) in {"ssh", "sudo"}):
            return True
    return False


def _is_interactive_command(command: str, *, depth: int) -> bool:
    if depth >= MAX_LEX_DEPTH:
        return True
    parsed = parse_shell_commands(command, depth=depth)
    if parsed.depth_exceeded:
        return True
    if any(_is_interactive_simple(cmd, depth=depth) for cmd in parsed.commands):
        return True
    if any(_is_interactive_command(sub, depth=depth + 1) for sub in parsed.substitutions):
        return True
    if parsed.incomplete:
        return upstream_is_interactive_command(command) or _touches_ssh_or_sudo(
            parsed.commands, depth
        )
    return False


def is_interactive_command(command: str) -> bool:
    """Return True when `command` invokes any interactive program or shell session."""
    return _is_interactive_command(command, depth=0)
