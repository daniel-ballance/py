"""SHIM(pydantic-ai-harness): Tokenize POSIX shell strings for interactive-command checks.

`pydantic_ai_harness.shell._policy.is_interactive_command()` matches only a flat prefix regex
on the raw command string. This single-pass tokenizer handles POSIX quoting, comments,
redirections, heredocs, arithmetic/conditional blocks, and embedded command/process
substitutions so `shell_commands.py` and `shell_policy.py` can classify every subcommand
without false positives on quoted text or heredoc bodies.

Retire alongside `shell_policy.py` when upstream `pydantic-ai-harness` ships structured
non-interactive classification for `ssh` and `sudo -n`.

Remove when: review-by: 2027-06-01
"""

from dataclasses import dataclass
from typing import Literal

from py_agent._shims.pydantic_ai_harness.shell_blocks import (
    PendingHeredoc,
    Token,
    consume_heredocs,
    scan_array_literal,
    scan_double_bracket,
    scan_embedded_substitutions,
)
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
class LexResult:
    """Top-level tokens, nested subcommand token streams, backtick bodies, and error flags."""

    tokens: tuple[Token, ...]
    sub_streams: tuple[tuple[Token, ...], ...]
    backticks: tuple[str, ...]
    incomplete: bool = False
    depth_exceeded: bool = False


class _Lexer:
    def __init__(
        self, text: str, *, pos: int = 0, stop_at_close_paren: bool = False, depth: int = 0
    ) -> None:
        self.cur = ScanCursor(text=text, pos=pos, depth=depth)
        self.stop_at_close_paren = stop_at_close_paren
        self.tokens: list[Token] = []
        self.sub_streams: list[tuple[Token, ...]] = []
        self.pending_heredocs: list[PendingHeredoc] = []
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
            consume_heredocs(self.cur, self.pending_heredocs, self._absorb_embedded)

    def _merge_sub(self, sub: _Lexer) -> None:
        self.sub_streams.extend(sub.sub_streams)
        self.cur.backticks.extend(sub.cur.backticks)
        self.cur.incomplete = self.cur.incomplete or sub.cur.incomplete
        self.cur.depth_exceeded = self.cur.depth_exceeded or sub.cur.depth_exceeded

    def scan_embedded(self) -> None:
        scan_embedded_substitutions(self.cur, self._scan_paren_or_arith)

    def _absorb_embedded(self, body: str) -> None:
        if self.cur.depth + 1 >= MAX_LEX_DEPTH:
            self.cur.depth_exceeded = True
            return
        sub = _Lexer(body, depth=self.cur.depth + 1)
        sub.scan_embedded()
        self._merge_sub(sub)

    def _try_arith_command(self) -> bool:
        cur = self.cur
        after_for = bool(
            self.tokens
            and self.tokens[-1].kind == "word"
            and not self.tokens[-1].quoted
            and self.tokens[-1].value == "for"
        )
        if not ((self._at_cmd_pos or after_for) and cur.text.startswith("((", cur.pos)):
            return False
        end = find_arith_end(cur.text, cur.pos + 2)
        if end is None:
            return False
        body = cur.text[cur.pos + 2 : end]
        cur.pos = end + 2
        self._absorb_embedded(body)
        self._at_cmd_pos = False
        return True

    def _read_operator(self) -> bool:
        cur = self.cur
        if self.expect_heredoc_op is not None:
            cur.incomplete, self.expect_heredoc_op = True, None
        if self._try_arith_command():
            return False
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
        while end < cur.length and cur.text[end].isascii() and cur.text[end].isdigit():
            end += 1
        if (
            end == cur.pos
            or end >= cur.length
            or cur.text[end] not in "<>"
            or cur.text.startswith(("<(", ">("), end)
        ):
            return False
        fd = 0 if cur.text[cur.pos : end].strip("0") == "" else 1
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
        cur, chars, quoted, saw_eq, is_assignment = self.cur, [], False, False, False
        while cur.pos < cur.length:
            ch = cur.text[cur.pos]
            if ch in _WORD_BREAK and not cur.text.startswith(("<(", ">("), cur.pos):
                break
            piece_q, hit_eq, eq_assign = self._read_word_piece(
                ch, chars, quoted=quoted, saw_eq=saw_eq
            )
            quoted = quoted or piece_q
            saw_eq = saw_eq or hit_eq
            is_assignment = is_assignment or eq_assign
            if eq_assign and cur.pos < cur.length and cur.text[cur.pos] == "(":
                scan_array_literal(cur, chars, self._scan_paren_or_arith)
        tok = Token("word", "".join(chars), quoted=quoted, is_assignment=is_assignment)
        if (
            self.expect_heredoc_op is None
            and self._at_cmd_pos
            and not tok.quoted
            and tok.value == "[["
        ):
            scan_double_bracket(cur, self._scan_paren_or_arith)
            self._at_cmd_pos = False
            return
        self.tokens.append(tok)
        if self.expect_heredoc_op is not None:
            self.pending_heredocs.append(
                PendingHeredoc(tok.value, self.expect_heredoc_op == "<<-", tok.quoted)
            )
            self.expect_heredoc_op = None
        else:
            self._track_case_word(tok)

    def _read_word_piece(
        self, ch: str, chars: list[str], *, quoted: bool, saw_eq: bool
    ) -> tuple[bool, bool, bool]:
        cur = self.cur
        if ch in {"'", '"'}:
            scan_single_quote(cur, chars) if ch == "'" else scan_double_quote(
                cur, chars, self._scan_paren_or_arith
            )
            return True, False, False
        if ch == "\\":
            return scan_backslash(cur, chars), False, False
        if ch == "$":
            was_q = scan_dollar(
                cur,
                chars,
                self._scan_paren_or_arith,
                allow_quote_prefix=True,
                in_double_quote=False,
            )
            return was_q, False, False
        if ch == "`" or cur.text.startswith(("<(", ">("), cur.pos):
            scan_backtick(
                cur, chars, in_double_quote=False
            ) if ch == "`" else self._scan_paren_subst(
                chars, prefix=cur.text[cur.pos : cur.pos + 2]
            )
            return False, False, False
        hit_eq = ch == "=" and not saw_eq
        eq_assign = False
        if hit_eq and not quoted:
            eq_assign = is_env_name("".join(chars).removesuffix("+"))
        chars.append(ch)
        cur.pos += 1
        return False, hit_eq, eq_assign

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
