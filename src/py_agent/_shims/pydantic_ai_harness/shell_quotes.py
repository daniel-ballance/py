"""SHIM(pydantic-ai-harness): Scan POSIX shell quotes, escapes, and substitutions.

Collaborator of `shell_lexer.py` for interactive-command classification. Scans single quotes,
ANSI-C `$'...'` quotes, double quotes, backslash escapes, parameter expansions `${...}`,
arithmetic expansions `$((...))`, and backtick substitutions while delegating `$(...)` and
process substitutions to the caller's lexer callback.

Retire alongside `shell_policy.py` when upstream `pydantic-ai-harness` ships structured
non-interactive classification for `ssh` and `sudo -n`.

Remove when: review-by: 2027-06-01
"""

from collections.abc import Callable
from dataclasses import dataclass, field

MAX_SCAN_DEPTH = 16
_DOUBLE_QUOTE_ESCAPES = frozenset('"\\$`')
_ANSI_C_ESCAPES = {"'": "'", '"': '"', "\\": "\\", "n": "\n", "r": "\r", "t": "\t"}
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_OCT_DIGITS = frozenset("01234567")

ParenScanner = Callable[[list[str], str], None]


@dataclass
class ScanCursor:
    """Mutable position and extracted substitution state shared across quote scanners."""

    text: str
    pos: int = 0
    depth: int = 0
    backticks: list[str] = field(default_factory=list)
    incomplete: bool = False
    depth_exceeded: bool = False

    @property
    def length(self) -> int:
        return len(self.text)


def is_env_name(name: str) -> bool:
    """Return True when `name` is a valid POSIX shell variable identifier."""
    if not name or not (name[0].isalpha() or name[0] == "_"):
        return False
    return all(ch.isalnum() or ch == "_" for ch in name[1:])


def _skip_dquote_span(text: str, pos: int) -> int:
    length = len(text)
    while pos < length:
        ch = text[pos]
        if ch == "\\" and pos + 1 < length:
            pos += 2
        elif ch == '"':
            return pos + 1
        else:
            pos += 1
    return length


def find_arith_end(text: str, start: int) -> int | None:
    """Return index of closing `))` for `$((...))` / `((...))`, or `None` for subshells."""
    pos, length, depth = start, len(text), 0
    while pos < length:
        ch = text[pos]
        if ch == "\\" and pos + 1 < length:
            pos += 2
        elif ch == "'":
            end = text.find("'", pos + 1)
            pos = length if end == -1 else end + 1
        elif ch == '"':
            pos = _skip_dquote_span(text, pos + 1)
        elif ch == "(":
            depth += 1
            pos += 1
        elif ch == ")":
            if depth > 0:
                depth -= 1
                pos += 1
            else:
                return pos if pos + 1 < length and text[pos + 1] == ")" else None
        else:
            pos += 1
    return None


def scan_backslash(cur: ScanCursor, chars: list[str]) -> bool:
    """Scan an unquoted backslash escape or line continuation; return True if literal."""
    if cur.pos + 1 >= cur.length:
        cur.incomplete = True
        cur.pos += 1
        return True
    nxt = cur.text[cur.pos + 1]
    cur.pos += 2
    if nxt == "\n":
        return False
    chars.append(nxt)
    return True


def scan_single_quote(cur: ScanCursor, chars: list[str]) -> None:
    """Scan a single-quoted literal span `'...'`."""
    cur.pos += 1
    end = cur.text.find("'", cur.pos)
    if end == -1:
        cur.incomplete = True
        chars.append(cur.text[cur.pos :])
        cur.pos = cur.length
        return
    chars.append(cur.text[cur.pos : end])
    cur.pos = end + 1


def _read_radix_digits(text: str, start: int, max_len: int, alphabet: frozenset[str]) -> str:
    end = min(start + max_len, len(text))
    idx = start
    while idx < end and text[idx] in alphabet:
        idx += 1
    return text[start:idx]


def _scan_ansi_c_escape(cur: ScanCursor, chars: list[str]) -> bool:
    if cur.pos + 1 >= cur.length:
        cur.incomplete = True
        cur.pos = cur.length
        return False
    nxt = cur.text[cur.pos + 1]
    if nxt in {"x", "u"}:
        digits = _read_radix_digits(cur.text, cur.pos + 2, 2 if nxt == "x" else 4, _HEX_DIGITS)
        if digits:
            chars.append(chr(int(digits, 16)))
            cur.pos += 2 + len(digits)
            return True
    if nxt in _OCT_DIGITS:
        digits = _read_radix_digits(cur.text, cur.pos + 1, 3, _OCT_DIGITS)
        chars.append(chr(int(digits, 8) & 0xFF))
        cur.pos += 1 + len(digits)
        return True
    chars.append(_ANSI_C_ESCAPES.get(nxt, f"\\{nxt}"))
    cur.pos += 2
    return True


def scan_ansi_c_quote(cur: ScanCursor, chars: list[str]) -> None:
    """Scan a bash/POSIX ANSI-C `$'...'` quoted span."""
    cur.pos += 2
    while cur.pos < cur.length:
        ch = cur.text[cur.pos]
        if ch == "'":
            cur.pos += 1
            return
        if ch == "\\":
            if not _scan_ansi_c_escape(cur, chars):
                return
        else:
            chars.append(ch)
            cur.pos += 1
    cur.incomplete = True


def _scan_dquote_escape(cur: ScanCursor, chars: list[str]) -> None:
    if cur.pos + 1 >= cur.length:
        cur.incomplete = True
        cur.pos = cur.length
        return
    nxt = cur.text[cur.pos + 1]
    cur.pos += 2
    if nxt != "\n":
        chars.append(nxt if nxt in _DOUBLE_QUOTE_ESCAPES else f"\\{nxt}")


def scan_double_quote(cur: ScanCursor, chars: list[str], scan_paren: ParenScanner) -> None:
    """Scan a double-quoted span `"..."`, extracting embedded substitutions."""
    cur.pos += 1
    while cur.pos < cur.length:
        ch = cur.text[cur.pos]
        if ch == '"':
            cur.pos += 1
            return
        if ch == "\\":
            _scan_dquote_escape(cur, chars)
        elif ch == "$":
            scan_dollar(cur, chars, scan_paren, allow_quote_prefix=False, in_double_quote=True)
        elif ch == "`":
            scan_backtick(cur, chars, in_double_quote=True)
        else:
            chars.append(ch)
            cur.pos += 1
    cur.incomplete = True


def scan_param_expansion(
    cur: ScanCursor,
    chars: list[str],
    scan_paren: ParenScanner,
    *,
    in_double_quote: bool,
) -> None:
    """Scan `${...}`, capturing any nested command or backtick substitutions."""
    if cur.depth + 1 >= MAX_SCAN_DEPTH:
        cur.depth_exceeded = True
        cur.pos = cur.length
        return
    start, depth = cur.pos, 1
    cur.pos += 2
    cur.depth += 1
    while cur.pos < cur.length and depth > 0:
        ch = cur.text[cur.pos]
        if ch == "\\" and cur.pos + 1 < cur.length:
            cur.pos += 2
        elif ch == "'" and not in_double_quote:
            scan_single_quote(cur, [])
        elif ch == '"':
            scan_double_quote(cur, [], scan_paren)
        elif ch == "$":
            scan_dollar(
                cur, [], scan_paren, allow_quote_prefix=not in_double_quote, in_double_quote=False
            )
        elif ch == "`":
            scan_backtick(cur, [], in_double_quote=in_double_quote)
        elif ch in "{}":
            depth += 1 if ch == "{" else -1
            cur.pos += 1
        else:
            cur.pos += 1
    cur.depth -= 1
    if depth > 0:
        cur.incomplete = True
    chars.append(cur.text[start : cur.pos])


def scan_backtick(cur: ScanCursor, chars: list[str], *, in_double_quote: bool) -> None:
    """Scan a backtick command substitution and record its unescaped inner command."""
    cur.pos += 1
    inner: list[str] = []
    escapable = '$`\\"' if in_double_quote else "$`\\"
    while cur.pos < cur.length:
        ch = cur.text[cur.pos]
        if ch == "`":
            cur.pos += 1
            body = "".join(inner)
            cur.backticks.append(body)
            chars.append(f"`{body}`")
            return
        if ch == "\\" and cur.pos + 1 < cur.length:
            nxt = cur.text[cur.pos + 1]
            cur.pos += 2
            if nxt != "\n":
                inner.append(nxt if nxt in escapable else f"\\{nxt}")
        else:
            inner.append(ch)
            cur.pos += 1
    cur.incomplete = True


def scan_dollar(
    cur: ScanCursor,
    chars: list[str],
    scan_paren: ParenScanner,
    *,
    allow_quote_prefix: bool,
    in_double_quote: bool,
) -> bool:
    """Scan a `$` construct (`$'...'`, `$"..."`, `$((...))`, `$(...)`, `${...}`, or `$`)."""
    if allow_quote_prefix and cur.text.startswith(("$'", '$"'), cur.pos):
        if cur.text[cur.pos + 1] == "'":
            scan_ansi_c_quote(cur, chars)
        else:
            cur.pos += 1
            scan_double_quote(cur, chars, scan_paren)
        return True
    if cur.text.startswith("$((", cur.pos):
        scan_paren(chars, "$((")
    elif cur.text.startswith("$(", cur.pos):
        scan_paren(chars, "$(")
    elif cur.text.startswith("${", cur.pos):
        scan_param_expansion(cur, chars, scan_paren, in_double_quote=in_double_quote)
    else:
        chars.append("$")
        cur.pos += 1
    return False
