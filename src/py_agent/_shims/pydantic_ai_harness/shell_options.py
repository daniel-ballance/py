"""SHIM(pydantic-ai-harness): Parse POSIX/GNU option flags and unwrap transparent wrappers.

Collaborator of `shell_policy.py` providing shared flag-arity parsing for `ssh`, `sudo`, and
transparent command wrappers (`env`, `command`, `exec`, `nohup`, `nice`, `timeout`) so flags
consuming an argument never confuse flag values with switches or command names.

Retire alongside `shell_policy.py` when upstream `pydantic-ai-harness` ships structured
non-interactive classification for `ssh` and `sudo -n`.

Remove when: review-by: 2027-06-01
"""

import posixpath
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from py_agent._shims.pydantic_ai_harness.shell_lexer import lex_shell
from py_agent._shims.pydantic_ai_harness.shell_quotes import is_env_name

_MAX_WRAPPER_HOPS = 16


@dataclass(frozen=True)
class OptionSpec:
    """Option arity specification for POSIX/GNU short and long flags."""

    short_no_arg: frozenset[str] = frozenset()
    short_with_arg: frozenset[str] = frozenset()
    long_no_arg: frozenset[str] = frozenset()
    long_with_arg: frozenset[str] = frozenset()
    long_optional_eq: frozenset[str] = frozenset()
    optional_trailing_short: frozenset[str] = frozenset()
    allow_sudo_assignments: bool = False


@dataclass(frozen=True)
class FlagScan:
    """Parsed `(option, value)` pairs, remaining positional arguments, and `--` indicator."""

    flags: tuple[tuple[str, str | None], ...]
    rest: tuple[str, ...]
    saw_end_opts: bool


_ENV_SPEC = OptionSpec(
    short_no_arg=frozenset("i0v"),
    short_with_arg=frozenset("auCSP"),
    long_no_arg=frozenset({"--ignore-environment", "--null", "--debug"}),
    long_with_arg=frozenset({"--argv0", "--unset", "--chdir", "--split-string"}),
    long_optional_eq=frozenset({"--default-signal", "--ignore-signal", "--block-signal"}),
)
_COMMAND_SPEC = OptionSpec(short_no_arg=frozenset("pVv"))
_EXEC_SPEC = OptionSpec(short_no_arg=frozenset("cl"), short_with_arg=frozenset("a"))
_TIMEOUT_SPEC = OptionSpec(
    short_no_arg=frozenset("v"),
    short_with_arg=frozenset("ks"),
    long_no_arg=frozenset({"--preserve-status", "--foreground", "--verbose"}),
    long_with_arg=frozenset({"--kill-after", "--signal"}),
)


def is_env_assignment(word: str) -> bool:
    """Return True when `word` is a `NAME=value` environment assignment."""
    name, sep, _ = word.partition("=")
    return bool(sep) and is_env_name(name)


def _scan_short_cluster(
    cluster: str, args: Sequence[str], idx: int, spec: OptionSpec
) -> tuple[int, list[tuple[str, str | None]]] | None:
    found: list[tuple[str, str | None]] = []
    for pos, flag in enumerate(cluster):
        if flag in spec.short_no_arg:
            found.append((flag, None))
            continue
        if flag not in spec.short_with_arg:
            return None
        rest = cluster[pos + 1 :]
        if rest:
            found.append((flag, rest))
            return 1, found
        if idx + 1 < len(args):
            found.append((flag, args[idx + 1]))
            return 2, found
        if flag in spec.optional_trailing_short:
            found.append((flag, None))
            return 1, found
        return None
    return 1, found


def _scan_long_option(
    tok: str, args: Sequence[str], idx: int, spec: OptionSpec
) -> tuple[int, tuple[str, str | None]] | None:
    opt, has_eq, val = tok.partition("=")
    if opt in spec.long_optional_eq:
        return 1, (opt, val if has_eq else None)
    if not has_eq and opt in spec.long_no_arg:
        return 1, (opt, None)
    if opt in spec.long_with_arg:
        if has_eq:
            return 1, (opt, val)
        if idx + 1 < len(args):
            return 2, (opt, args[idx + 1])
    return None


def scan_options(args: Sequence[str], spec: OptionSpec) -> FlagScan | None:
    """Scan options up to `--` or the first positional argument; return `None` on bad syntax."""
    found: list[tuple[str, str | None]] = []
    idx, count, saw_end = 0, len(args), False
    while idx < count:
        tok = args[idx]
        if tok == "--":
            idx += 1
            saw_end = True
            break
        if tok.startswith("--"):
            res = _scan_long_option(tok, args, idx, spec)
            if res is None:
                return None
            step, item = res
            found.append(item)
            idx += step
        elif tok.startswith("-") and tok != "-":
            res_s = _scan_short_cluster(tok[1:], args, idx, spec)
            if res_s is None:
                return None
            step, items = res_s
            found.extend(items)
            idx += step
        elif spec.allow_sudo_assignments and "=" in tok and not tok.startswith(("/", "-", "=")):
            idx += 1
        else:
            break
    return FlagScan(flags=tuple(found), rest=tuple(args[idx:]), saw_end_opts=saw_end)


def _split_env_string(raw: str) -> list[str] | None:
    """Split a GNU `env -S` string into tokens; return `None` if malformed."""
    lexed = lex_shell(raw)
    if lexed.incomplete or lexed.depth_exceeded or any(tok.kind != "word" for tok in lexed.tokens):
        return None
    return [tok.value for tok in lexed.tokens]


def _step_env_option(args: Sequence[str], idx: int) -> tuple[int, str | None] | None:
    tok = args[idx]
    if tok.startswith("--"):
        res = _scan_long_option(tok, args, idx, _ENV_SPEC)
        if res is None:
            return None
        step, (name, val) = res
        return step, (val if name == "--split-string" else None)
    res_s = _scan_short_cluster(tok[1:], args, idx, _ENV_SPEC)
    if res_s is None:
        return None
    step, items = res_s
    split = next((val for name, val in items if name == "S" and val is not None), None)
    return step, split


def _unwrap_env(args: Sequence[str]) -> tuple[tuple[str, ...] | None, bool]:
    idx, count = 0, len(args)
    while idx < count:
        tok = args[idx]
        if tok == "--":
            idx += 1
            break
        if tok == "-":
            idx += 1
            continue
        if not tok.startswith("-"):
            break
        stepped = _step_env_option(args, idx)
        if stepped is None:
            return None, False
        step, split = stepped
        if split is not None:
            parts = _split_env_string(split)
            if parts is None:
                return None, True
            return ("env", *parts, *args[idx + step :]), False
        idx += step
    rest = list(args[idx:])
    while rest and is_env_assignment(rest[0]):
        rest.pop(0)
    return tuple(rest), False


def _unwrap_command(args: Sequence[str]) -> tuple[str, ...] | None:
    scan = scan_options(args, _COMMAND_SPEC)
    if scan is None:
        return None
    return () if any(flag in "vV" for flag, _ in scan.flags) else scan.rest


def _unwrap_exec(args: Sequence[str]) -> tuple[str, ...] | None:
    scan = scan_options(args, _EXEC_SPEC)
    return None if scan is None else scan.rest


def _unwrap_nohup(args: Sequence[str]) -> tuple[str, ...]:
    return tuple(args[1:] if args and args[0] == "--" else args)


def _unwrap_nice(args: Sequence[str]) -> tuple[str, ...] | None:
    idx, count = 0, len(args)
    while idx < count:
        tok = args[idx]
        if tok == "--":
            idx += 1
            break
        if tok in {"--adjustment", "-n"}:
            if idx + 1 >= count:
                return None
            idx += 2
        elif tok.startswith(("--adjustment=", "-n")) or (
            len(tok) > 1 and tok[0] in "-+" and tok[1:].isdigit()
        ):
            idx += 1
        else:
            break
    return tuple(args[idx:])


def _unwrap_timeout(args: Sequence[str]) -> tuple[str, ...] | None:
    scan = scan_options(args, _TIMEOUT_SPEC)
    return None if scan is None else scan.rest[1:]


_SIMPLE_UNWRAPPERS: dict[str, Callable[[Sequence[str]], tuple[str, ...] | None]] = {
    "command": _unwrap_command,
    "exec": _unwrap_exec,
    "nohup": _unwrap_nohup,
    "nice": _unwrap_nice,
    "timeout": _unwrap_timeout,
}


def unwrap_wrappers(argv: tuple[str, ...]) -> tuple[tuple[str, ...], bool]:
    """Strip transparent command wrappers (`env`, `command`, `exec`, `nohup`, `nice`, `timeout`)."""
    current = argv
    for _ in range(_MAX_WRAPPER_HOPS):
        if not current:
            return (), False
        name, rest = posixpath.basename(current[0]), current[1:]
        if name == "env":
            unwrapped, force = _unwrap_env(rest)
            if force:
                return current, True
        elif (unwrapper := _SIMPLE_UNWRAPPERS.get(name)) is not None:
            unwrapped = unwrapper(rest)
        else:
            return current, False
        if unwrapped is None:
            return current, False
        current = unwrapped
    return current, True
