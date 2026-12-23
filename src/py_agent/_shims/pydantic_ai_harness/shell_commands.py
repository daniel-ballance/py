"""SHIM(pydantic-ai-harness): Extract simple commands from lexed POSIX shell streams.

Turns the token stream produced by `shell_lexer.py` into simple commands with their effective
argv and whether stdin receives a script (heredoc, here-string, input file, or pipeline),
skipping shell control-flow headers, redirections, and leading variable assignments.

Retire alongside `shell_policy.py` when upstream `pydantic-ai-harness` ships structured
non-interactive classification for `ssh` and `sudo -n`.

Remove when: review-by: 2027-06-01
"""

from collections.abc import Sequence
from dataclasses import dataclass

from py_agent._shims.pydantic_ai_harness.shell_blocks import Token
from py_agent._shims.pydantic_ai_harness.shell_lexer import lex_shell

_CASE_SEPARATORS = frozenset({";;", ";&", ";;&"})
_SEPARATOR_OPS = frozenset({";", "&", "&&", "||", "|", "|&", "(", ")", ";;", ";&", ";;&"})
_PIPE_OPS = frozenset({"|", "|&"})
_CMD_PREFIX_KEYWORDS = frozenset(
    {"if", "elif", "then", "else", "while", "until", "do", "!", "coproc", "fi", "done"}
)


@dataclass(frozen=True)
class SimpleCommand:
    """A single simple command extracted from a POSIX shell string."""

    argv: tuple[str, ...]
    has_stdin_script: bool = False
    has_own_stdin: bool = False
    stdin_closed: bool = False


@dataclass(frozen=True)
class ParsedShell:
    """Parsed simple commands, backtick substitutions, and error flags."""

    commands: tuple[SimpleCommand, ...]
    substitutions: tuple[str, ...]
    incomplete: bool = False
    depth_exceeded: bool = False


class _CommandExtractor:
    def __init__(self, tokens: Sequence[Token]) -> None:
        self.tokens = tokens
        self.index = 0
        self.commands: list[SimpleCommand] = []
        self.argv: list[str] = []
        self.has_stdin = False
        self.stdin_closed = False
        self.piped_in = False
        self.after_pipe = False
        self.case_depth = 0
        self.skip_mode: str | None = None
        self.skip_time_p = False
        self.group_starts: list[int] = []
        self.closed_group: tuple[int, int] | None = None

    def extract(self) -> list[SimpleCommand]:
        while self.index < len(self.tokens):
            tok = self.tokens[self.index]
            self.index += 1
            if self.skip_mode is not None:
                self._handle_skip_mode(tok)
            elif tok.kind == "block":
                self._flush()
                self.after_pipe = False
                self.closed_group = None
            elif tok.kind == "newline" or (tok.kind == "op" and tok.value in _SEPARATOR_OPS):
                self._handle_separator(tok)
            elif tok.kind in {"redir", "heredoc", "herestring"}:
                self._handle_redirection(tok)
            else:
                self._handle_word(tok)
        self._flush()
        return self.commands

    def _flush(self) -> None:
        if self.argv:
            self.commands.append(
                SimpleCommand(
                    tuple(self.argv),
                    has_stdin_script=self.has_stdin or self.piped_in,
                    has_own_stdin=self.has_stdin,
                    stdin_closed=self.stdin_closed,
                )
            )
            self.argv = []
        self.has_stdin = False
        self.stdin_closed = False

    def _handle_skip_mode(self, tok: Token) -> None:
        mode = self.skip_mode
        if mode == "for_var":
            if tok.kind in {"block", "newline"} or (tok.kind == "op" and tok.value in {";", "&"}):
                self.skip_mode = None
            else:
                self.skip_mode = "for_in"
        elif mode == "for_in":
            if (
                tok.kind == "newline"
                or (tok.kind == "op" and tok.value in {";", "&"})
                or (tok.kind == "word" and not tok.quoted and tok.value == "do")
            ):
                self.skip_mode = None
        elif mode == "case_word":
            self.skip_mode = "case_in"
        elif mode == "case_in":
            self.skip_mode = "case_pattern" if tok.value == "in" and not tok.quoted else None
        elif mode == "case_pattern":
            self._handle_case_pattern(tok)
        elif mode == "func_name":
            self._handle_func_name()

    def _handle_case_pattern(self, tok: Token) -> None:
        if tok.kind == "op" and tok.value == ")":
            self.skip_mode = None
        elif tok.kind == "word" and not tok.quoted and tok.value == "esac":
            self.case_depth = max(0, self.case_depth - 1)
            self.skip_mode = None

    def _handle_func_name(self) -> None:
        self.skip_mode = None
        if (
            self.index + 1 < len(self.tokens)
            and self.tokens[self.index].kind == "op"
            and self.tokens[self.index].value == "("
            and self.tokens[self.index + 1].kind == "op"
            and self.tokens[self.index + 1].value == ")"
        ):
            self.index += 2

    def _handle_separator(self, tok: Token) -> None:
        if (
            tok.kind == "op"
            and tok.value == "("
            and len(self.argv) == 1
            and self.index < len(self.tokens)
            and self.tokens[self.index].kind == "op"
            and self.tokens[self.index].value == ")"
        ):
            self.argv, self.has_stdin, self.stdin_closed, self.closed_group = [], False, False, None
            self.after_pipe = False
            self.index += 1
            return
        self._flush()
        self.skip_time_p = False
        self._update_groups_and_pipe(tok)
        if tok.kind == "op" and tok.value in _CASE_SEPARATORS and self.case_depth > 0:
            self.skip_mode = "case_pattern"

    def _update_groups_and_pipe(self, tok: Token) -> None:
        if tok.kind == "op" and tok.value == "(":
            self.group_starts.append(len(self.commands))
            self.closed_group = None
            self.after_pipe = False
            return
        if tok.kind == "op" and tok.value == ")":
            start = self.group_starts.pop() if self.group_starts else len(self.commands)
            self.closed_group = (start, len(self.commands))
            self.piped_in = False
            self.after_pipe = False
            return
        self.closed_group = None
        if tok.kind == "op" and tok.value in _PIPE_OPS:
            self.piped_in = True
            self.after_pipe = True
        elif tok.kind == "newline" and self.after_pipe:
            pass
        else:
            self.piped_in = False
            self.after_pipe = False

    def _apply_group_stdin(
        self, group: tuple[int, int], *, provides_stdin: bool, closes_stdin: bool
    ) -> None:
        start, end = group
        for idx in range(start, end):
            cmd = self.commands[idx]
            if provides_stdin and not cmd.stdin_closed and not cmd.has_stdin_script:
                self.commands[idx] = SimpleCommand(
                    cmd.argv,
                    has_stdin_script=True,
                    has_own_stdin=cmd.has_own_stdin,
                    stdin_closed=False,
                )
            elif closes_stdin:
                self.commands[idx] = SimpleCommand(
                    cmd.argv,
                    has_stdin_script=cmd.has_own_stdin,
                    has_own_stdin=cmd.has_own_stdin,
                    stdin_closed=cmd.stdin_closed,
                )

    def _handle_redirection(self, tok: Token) -> None:
        self.after_pipe = False
        target: Token | None = None
        if self.index < len(self.tokens) and self.tokens[self.index].kind == "word":
            target = self.tokens[self.index]
            self.index += 1
        if tok.fd not in {None, 0}:
            return
        provides_stdin = tok.kind in {"heredoc", "herestring"} or (
            tok.value == "<" and target is not None and target.value != "/dev/null"
        )
        closes_stdin = tok.value == "<" and target is not None and target.value == "/dev/null"
        if not self.argv and self.closed_group is not None:
            self._apply_group_stdin(
                self.closed_group, provides_stdin=provides_stdin, closes_stdin=closes_stdin
            )
            return
        if provides_stdin:
            self.has_stdin = True
            self.stdin_closed = False
        elif closes_stdin:
            self.has_stdin = False
            self.stdin_closed = True
            self.piped_in = False

    def _handle_word(self, tok: Token) -> None:
        self.after_pipe = False
        if self.argv:
            self.argv.append(tok.value)
            return
        if self.skip_time_p and not tok.quoted and tok.value == "-p":
            self.skip_time_p = False
            return
        self.skip_time_p = False
        if not tok.quoted and self._consume_prefix_keyword(tok.value):
            return
        self.closed_group = None
        if tok.is_assignment:
            return
        self.argv.append(tok.value)

    def _consume_prefix_keyword(self, val: str) -> bool:
        handled = True
        if val == "{":
            self.group_starts.append(len(self.commands))
            self.closed_group = None
        elif val == "}":
            start = self.group_starts.pop() if self.group_starts else len(self.commands)
            self.closed_group = (start, len(self.commands))
        elif val in _CMD_PREFIX_KEYWORDS:
            self.closed_group = None
        elif val == "time":
            self.skip_time_p = True
        elif val == "esac":
            self.case_depth = max(0, self.case_depth - 1)
        elif val in {"for", "select"}:
            self.skip_mode = "for_var"
        elif val == "case":
            self.case_depth += 1
            self.skip_mode = "case_word"
        elif val == "function":
            self.skip_mode = "func_name"
        else:
            handled = False
        return handled


def parse_shell_commands(command: str, *, depth: int = 0) -> ParsedShell:
    """Parse a POSIX shell command string into simple commands and backtick substitutions."""
    lexed = lex_shell(command, depth=depth)
    commands: list[SimpleCommand] = []
    for stream in (lexed.tokens, *lexed.sub_streams):
        commands.extend(_CommandExtractor(stream).extract())
    return ParsedShell(
        commands=tuple(commands),
        substitutions=lexed.backticks,
        incomplete=lexed.incomplete,
        depth_exceeded=lexed.depth_exceeded,
    )
