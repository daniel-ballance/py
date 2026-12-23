"""SHIM(pydantic-ai-harness): Scan bash compound blocks and unquoted heredoc bodies.

Collaborator of `shell_lexer.py` for interactive-command classification. Scans bash array
literals `NAME=(...)`, bash `[[ ... ]]` conditional expressions, embedded substitution bodies
(unquoted heredocs and arithmetic expressions), and heredoc line queues without emitting
inner words or operators as standalone shell commands.

Retire alongside `shell_policy.py` when upstream `pydantic-ai-harness` ships structured
non-interactive classification for `ssh` and `sudo -n`.

Remove when: review-by: 2027-06-01
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from py_agent._shims.pydantic_ai_harness.shell_quotes import (
    ParenScanner,
    ScanCursor,
    is_env_name,
    scan_backslash,
    scan_backtick,
    scan_dollar,
    scan_double_quote,
    scan_single_quote,
)

_BRACKET_WORD_BREAK = frozenset(" \t\r\n;|&()<>")


@dataclass(frozen=True)
class Token:
    """Single POSIX shell lexical token."""

    kind: Literal["word", "op", "redir", "heredoc", "herestring", "newline", "block"]
    value: str
    quoted: bool = False
    is_assignment: bool = False
    fd: int | None = None


@dataclass(frozen=True)
class LexResult:
    """Top-level tokens, nested subcommand token streams, backtick bodies, and error flags."""

    tokens: tuple[Token, ...]
    sub_streams: tuple[tuple[Token, ...], ...]
    backticks: tuple[str, ...]
    incomplete: bool = False
    depth_exceeded: bool = False


@dataclass(frozen=True)
class PendingHeredoc:
    """Queued heredoc delimiter awaiting consumption at the next newline."""

    delimiter: str
    strip_tabs: bool
    quoted: bool


def _scan_quoted_or_subst(cur: ScanCursor, ch: str, scan_paren: ParenScanner) -> bool:
    if ch == "'":
        scan_single_quote(cur, [])
    elif ch == '"':
        scan_double_quote(cur, [], scan_paren)
    elif ch == "\\":
        scan_backslash(cur, [])
    elif ch == "$":
        scan_dollar(cur, [], scan_paren, allow_quote_prefix=True, in_double_quote=False)
    elif ch == "`":
        scan_backtick(cur, [], in_double_quote=False)
    elif cur.text.startswith(("<(", ">("), cur.pos):
        scan_paren([], cur.text[cur.pos : cur.pos + 2])
    else:
        return False
    return True


def scan_embedded_substitutions(cur: ScanCursor, scan_paren: ParenScanner) -> None:
    """Scan unquoted heredoc or arithmetic text for `$()`, `${}`, and backticks."""
    while cur.pos < cur.length:
        ch = cur.text[cur.pos]
        if ch == "\\" and cur.pos + 1 < cur.length:
            cur.pos += 2
        elif ch == "$":
            scan_dollar(cur, [], scan_paren, allow_quote_prefix=False, in_double_quote=False)
        elif ch == "`":
            scan_backtick(cur, [], in_double_quote=False)
        else:
            cur.pos += 1


def consume_heredocs(
    cur: ScanCursor,
    queue: list[PendingHeredoc],
    absorb_embedded: Callable[[str], None],
) -> None:
    """Consume all queued heredoc bodies starting at `cur.pos`."""
    pending_items = list(queue)
    queue.clear()
    for pending in pending_items:
        body_lines: list[str] = []
        while cur.pos < cur.length:
            nl = cur.text.find("\n", cur.pos)
            line = cur.text[cur.pos :] if nl == -1 else cur.text[cur.pos : nl]
            cur.pos = cur.length if nl == -1 else nl + 1
            if (line.lstrip("\t") if pending.strip_tabs else line) == pending.delimiter:
                break
            body_lines.append(line)
        if not pending.quoted and body_lines:
            absorb_embedded("\n".join(body_lines))


def scan_array_literal(cur: ScanCursor, chars: list[str], scan_paren: ParenScanner) -> None:
    """Scan a bash array literal `(...)` after `NAME=` / `NAME+=`, capturing substitutions."""
    start, depth = cur.pos, 1
    cur.pos += 1
    while cur.pos < cur.length and depth > 0:
        ch = cur.text[cur.pos]
        if _scan_quoted_or_subst(cur, ch, scan_paren):
            continue
        if ch == "#" and (cur.pos == start + 1 or cur.text[cur.pos - 1] in " \t\n("):
            end = cur.text.find("\n", cur.pos)
            cur.pos = cur.length if end == -1 else end
        elif ch in "()":
            depth += 1 if ch == "(" else -1
            cur.pos += 1
        else:
            cur.pos += 1
    if depth > 0:
        cur.incomplete = True
    chars.append(cur.text[start : cur.pos])


def scan_subscript(cur: ScanCursor, chars: list[str], scan_paren: ParenScanner) -> None:
    """Scan a bash array subscript `[...]` in `NAME[expr]=val`, capturing substitutions."""
    start, depth = cur.pos, 1
    cur.pos += 1
    while cur.pos < cur.length and depth > 0:
        ch = cur.text[cur.pos]
        if _scan_quoted_or_subst(cur, ch, scan_paren):
            continue
        if ch in "[]":
            depth += 1 if ch == "[" else -1
        cur.pos += 1
    if depth > 0:
        cur.incomplete = True
    chars.append(cur.text[start : cur.pos])


def scan_word_piece(
    cur: ScanCursor,
    chars: list[str],
    scan_paren: ParenScanner,
    *,
    state: tuple[bool, bool, bool],
) -> tuple[bool, bool, bool]:
    """Scan one piece of a shell word; `state` is `(quoted, saw_eq, at_cmd_pos)`."""
    quoted, saw_eq, at_cmd_pos = state
    ch = cur.text[cur.pos]
    if ch in {"'", '"'}:
        scan_single_quote(cur, chars) if ch == "'" else scan_double_quote(cur, chars, scan_paren)
        return True, False, False
    if ch == "\\":
        return scan_backslash(cur, chars), False, False
    if ch == "$":
        was_q = scan_dollar(cur, chars, scan_paren, allow_quote_prefix=True, in_double_quote=False)
        return was_q, False, False
    if ch == "`" or cur.text.startswith(("<(", ">("), cur.pos):
        scan_backtick(cur, chars, in_double_quote=False) if ch == "`" else scan_paren(
            chars, cur.text[cur.pos : cur.pos + 2]
        )
        return False, False, False
    if at_cmd_pos and ch == "[" and not quoted and not saw_eq and is_env_name("".join(chars)):
        scan_subscript(cur, chars, scan_paren)
        return False, False, False
    hit_eq = ch == "=" and not saw_eq
    eq_assign = False
    if hit_eq and not quoted:
        base = "".join(chars).removesuffix("+").partition("[")[0]
        eq_assign = is_env_name(base)
    chars.append(ch)
    cur.pos += 1
    return False, hit_eq, eq_assign


def scan_double_bracket(cur: ScanCursor, scan_paren: ParenScanner) -> None:
    """Scan a bash `[[ ... ]]` conditional expression up to unquoted `]]`."""
    at_word_start = True
    while cur.pos < cur.length:
        ch = cur.text[cur.pos]
        if at_word_start and cur.text.startswith("]]", cur.pos):
            after = cur.pos + 2
            if after >= cur.length or cur.text[after] in _BRACKET_WORD_BREAK:
                cur.pos = after
                return
        if _scan_quoted_or_subst(cur, ch, scan_paren):
            at_word_start = False
        else:
            at_word_start = ch in _BRACKET_WORD_BREAK
            cur.pos += 1
    cur.incomplete = True
