"""SHIM(pydantic-ai-harness): Tokenize POSIX shell strings for interactive-command checks.

`pydantic_ai_harness.shell._policy.is_interactive_command()` matches only a flat prefix regex
on the raw command string. This single-pass tokenizer handles POSIX quoting, comments,
redirections, heredocs, and embedded command/process substitutions so `shell_commands.py` and
`shell_policy.py` can classify every subcommand without false positives on quoted text or
heredoc bodies.

Retire alongside `shell_policy.py` when upstream `pydantic-ai-harness` ships structured
non-interactive classification for `ssh` and `sudo -n`.

Remove when: review-by: 2027-06-01
"""

from dataclasses import dataclass
from typing import Literal

from py_agent._shims.pydantic_ai_harness.shell_quotes import (
    MAX_SCAN_DEPTH,
    ScanCursor,
    find_arith_end,
    is_env_name,
    scan_backslash,
    scan_backtick,
    scan_dollar,
    scan_double_quote,
    scan_single_quote,
)

MAX_LEX_DEPTH = MAX_SCAN_DEPTH
_WHITESPACE = frozenset(" \t\r")
_WORD_BREAK = frozenset(" \t\r\n;|&()<>")
_CONTROL_OPS = (";;&", "&&", "||", "|&", ";;", ";&", ";", "&", "|", "(", ")")
_REDIR_OPS = ("<<-", "<<<", "<<", ">>", ">|", ">&", "<>", "<&", "<", ">")
_CASE_SEPARATORS = frozenset({";;", ";&", ";;&"})
_CMD_PREFIX_KEYWORDS = frozenset(
    {"if", "elif", "then", "else", "while", "until", "do", "{", "!", "coproc"}
)


@dataclass(frozen=True)
class Token:
    """Single POSIX shell lexical token."""

    kind: Literal["word", "op", "redir", "heredoc", "herestring", "newline"]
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
class _PendingHeredoc:
    delimiter: str
    strip_tabs: bool
    quoted: bool


class _Lexer:
    def __init__(
        self, text: str, *, pos: int = 0, stop_at_close_paren: bool = False, depth: int = 0
    ) -> None:
        self.cur = ScanCursor(text=text, pos=pos, depth=depth)
        self.stop_at_close_paren = stop_at_close_paren
        self.tokens: list[Token] = []
        self.sub_streams: list[tuple[Token, ...]] = []
        self.pending_heredocs: list[_PendingHeredoc] = []
        self.expect_heredoc_op: str | None = None
        self._paren_depth = 0
        self._case_depth = 0
        self._case_stage: Literal["none", "word", "in", "pattern"] = "none"
        self._at_cmd_pos = True

    def lex(self) -> None:
        closed, cur = False, self.cur
        while cur.pos < cur.length:
            self._skip_horizontal_ws()
            if cur.pos >= cur.length:
                break
            ch = cur.text[cur.pos]
            if ch == "\n":
                self._read_newline()
            elif ch == "#":
                end = cur.text.find("\n", cur.pos)
                cur.pos = cur.length if end == -1 else end
            elif ch in ";|&()":
                if self._read_operator():
                    closed = True
                    break
            elif ch in "<>" and not cur.text.startswith(("<(", ">("), cur.pos):
                self._read_redirection(fd=None)
            elif not self._try_fd_redirection():
                self._read_word()
        if self.expect_heredoc_op is not None or (self.stop_at_close_paren and not closed):
            cur.incomplete = True

    def scan_embedded(self) -> None:
        """Scan unquoted heredoc or arithmetic text for `$()`, `${}`, and backticks."""
        cur = self.cur
        while cur.pos < cur.length:
            ch = cur.text[cur.pos]
            if ch == "\\" and cur.pos + 1 < cur.length:
                cur.pos += 2
            elif ch == "$":
                scan_dollar(
                    cur,
                    [],
                    self._scan_paren_or_arith,
                    allow_quote_prefix=False,
                    in_double_quote=False,
                )
            elif ch == "`":
                scan_backtick(cur, [], in_double_quote=False)
            else:
                cur.pos += 1

    def _skip_horizontal_ws(self) -> None:
        cur = self.cur
        while cur.pos < cur.length:
            ch = cur.text[cur.pos]
            if ch in _WHITESPACE:
                cur.pos += 1
            elif ch == "\\" and cur.pos + 1 < cur.length and cur.text[cur.pos + 1] == "\n":
                cur.pos += 2
            else:
                break

    def _read_newline(self) -> None:
        if self.expect_heredoc_op is not None:
            self.cur.incomplete, self.expect_heredoc_op = True, None
        self.tokens.append(Token("newline", "\n"))
        self.cur.pos += 1
        self._at_cmd_pos = True
        if self.pending_heredocs:
            self._consume_heredocs()

    def _consume_heredocs(self) -> None:
        cur, queue = self.cur, list(self.pending_heredocs)
        self.pending_heredocs.clear()
        for pending in queue:
            body_lines: list[str] = []
            while cur.pos < cur.length:
                nl = cur.text.find("\n", cur.pos)
                line = cur.text[cur.pos :] if nl == -1 else cur.text[cur.pos : nl]
                cur.pos = cur.length if nl == -1 else nl + 1
                if (line.lstrip("\t") if pending.strip_tabs else line) == pending.delimiter:
                    break
                body_lines.append(line)
            if not pending.quoted and body_lines:
                self._absorb_embedded("\n".join(body_lines))

    def _merge_sub(self, sub: _Lexer) -> None:
        self.sub_streams.extend(sub.sub_streams)
        self.cur.backticks.extend(sub.cur.backticks)
        self.cur.incomplete = self.cur.incomplete or sub.cur.incomplete
        self.cur.depth_exceeded = self.cur.depth_exceeded or sub.cur.depth_exceeded

    def _absorb_embedded(self, body: str) -> None:
        sub = _Lexer(body, depth=self.cur.depth)
        sub.scan_embedded()
        self._merge_sub(sub)

    def _read_operator(self) -> bool:
        cur = self.cur
        if self.expect_heredoc_op is not None:
            cur.incomplete, self.expect_heredoc_op = True, None
        for amp_redir in ("&>>", "&>"):
            if cur.text.startswith(amp_redir, cur.pos):
                self.tokens.append(Token("redir", amp_redir))
                cur.pos += len(amp_redir)
                return False
        op = next(tok for tok in _CONTROL_OPS if cur.text.startswith(tok, cur.pos))
        if (
            op == ")"
            and self.stop_at_close_paren
            and self._paren_depth == 0
            and self._case_stage != "pattern"
        ):
            cur.pos += 1
            return True
        cur.pos += len(op)
        self.tokens.append(Token("op", op))
        self._track_op(op)
        return False

    def _track_op(self, op: str) -> None:
        if op == "(":
            self._paren_depth += 1
        elif op == ")":
            self._paren_depth = max(0, self._paren_depth - 1)
            if self._paren_depth == 0 and self._case_stage == "pattern":
                self._case_stage = "none"
        elif op in _CASE_SEPARATORS and self._case_depth > 0:
            self._case_stage = "pattern"
        self._at_cmd_pos = True

    def _try_fd_redirection(self) -> bool:
        cur, end = self.cur, self.cur.pos
        while end < cur.length and cur.text[end].isdigit():
            end += 1
        if (
            end == cur.pos
            or end >= cur.length
            or cur.text[end] not in "<>"
            or cur.text.startswith(("<(", ">("), end)
        ):
            return False
        fd = int(cur.text[cur.pos : end])
        cur.pos = end
        self._read_redirection(fd=fd)
        return True

    def _read_redirection(self, *, fd: int | None) -> None:
        cur = self.cur
        op = next(tok for tok in _REDIR_OPS if cur.text.startswith(tok, cur.pos))
        cur.pos += len(op)
        if op in {"<<", "<<-"}:
            self.tokens.append(Token("heredoc", op, fd=fd))
            self.expect_heredoc_op = op
        else:
            kind: Literal["herestring", "redir"] = "herestring" if op == "<<<" else "redir"
            self.tokens.append(Token(kind, op, fd=fd))

    def _read_word(self) -> None:
        cur, chars, quoted, is_assignment = self.cur, [], False, False
        while cur.pos < cur.length:
            ch = cur.text[cur.pos]
            if ch in _WORD_BREAK and not cur.text.startswith(("<(", ">("), cur.pos):
                break
            piece_q, eq_assign = self._read_word_piece(
                ch, chars, quoted=quoted, is_assignment=is_assignment
            )
            quoted = quoted or piece_q
            is_assignment = is_assignment or eq_assign
        tok = Token("word", "".join(chars), quoted=quoted, is_assignment=is_assignment)
        self.tokens.append(tok)
        if self.expect_heredoc_op is not None:
            self.pending_heredocs.append(
                _PendingHeredoc(tok.value, self.expect_heredoc_op == "<<-", tok.quoted)
            )
            self.expect_heredoc_op = None
        else:
            self._track_case_word(tok)

    def _read_word_piece(
        self, ch: str, chars: list[str], *, quoted: bool, is_assignment: bool
    ) -> tuple[bool, bool]:
        cur = self.cur
        if ch in {"'", '"'}:
            scan_single_quote(cur, chars) if ch == "'" else scan_double_quote(
                cur, chars, self._scan_paren_or_arith
            )
            return True, False
        if ch == "\\":
            return scan_backslash(cur, chars), False
        if ch == "$":
            return scan_dollar(
                cur,
                chars,
                self._scan_paren_or_arith,
                allow_quote_prefix=True,
                in_double_quote=False,
            ), False
        if ch == "`" or cur.text.startswith(("<(", ">("), cur.pos):
            scan_backtick(
                cur, chars, in_double_quote=False
            ) if ch == "`" else self._scan_paren_subst(
                chars, prefix=cur.text[cur.pos : cur.pos + 2]
            )
            return False, False
        eq_assign = ch == "=" and not quoted and not is_assignment and is_env_name("".join(chars))
        chars.append(ch)
        cur.pos += 1
        return False, eq_assign

    def _track_case_word(self, tok: Token) -> None:
        if self._case_stage == "word":
            self._case_stage = "in"
            return
        if self._case_stage == "in":
            self._case_stage = "pattern" if not tok.quoted and tok.value == "in" else "none"
            return
        if not tok.quoted and tok.value == "esac" and self._case_depth > 0:
            self._case_depth -= 1
            self._case_stage = "none"
            self._at_cmd_pos = True
            return
        if self._at_cmd_pos and tok.is_assignment:
            return
        if self._at_cmd_pos and not tok.quoted and tok.value == "case":
            self._case_depth += 1
            self._case_stage = "word"
            self._at_cmd_pos = False
        elif not (self._at_cmd_pos and not tok.quoted and tok.value in _CMD_PREFIX_KEYWORDS):
            self._at_cmd_pos = False

    def _scan_paren_or_arith(self, chars: list[str], prefix: str) -> None:
        if prefix == "$((":
            cur = self.cur
            end = find_arith_end(cur.text, cur.pos + 3)
            if end is not None:
                body = cur.text[cur.pos + 3 : end]
                chars.append(cur.text[cur.pos : end + 2])
                cur.pos = end + 2
                self._absorb_embedded(body)
                return
            prefix = "$("
        self._scan_paren_subst(chars, prefix=prefix)

    def _scan_paren_subst(self, chars: list[str], *, prefix: str) -> None:
        cur, start = self.cur, self.cur.pos
        cur.pos += len(prefix)
        if cur.depth + 1 >= MAX_LEX_DEPTH:
            cur.depth_exceeded = True
            cur.pos = cur.length
            return
        sub = _Lexer(cur.text, pos=cur.pos, stop_at_close_paren=True, depth=cur.depth + 1)
        sub.lex()
        cur.pos = sub.cur.pos
        chars.append(cur.text[start : cur.pos])
        self.sub_streams.append(tuple(sub.tokens))
        self._merge_sub(sub)


def lex_shell(command: str, *, depth: int = 0) -> LexResult:
    """Lex a POSIX shell string into tokens, nested command streams, and backtick bodies."""
    if depth >= MAX_LEX_DEPTH:
        return LexResult(tokens=(), sub_streams=(), backticks=(), depth_exceeded=True)
    lexer = _Lexer(command, depth=depth)
    lexer.lex()
    return LexResult(
        tokens=tuple(lexer.tokens),
        sub_streams=tuple(lexer.sub_streams),
        backticks=tuple(lexer.cur.backticks),
        incomplete=lexer.cur.incomplete,
        depth_exceeded=lexer.cur.depth_exceeded,
    )
