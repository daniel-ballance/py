"""Pure Pi-style header, diff, and tight collapsed preview formatters for ToolCallCard."""

import difflib
import json
from collections.abc import Sequence

from ag_ui.core import ContentPart, TextPart
from textual.content import Content

from py_agent.interfaces.tui.chrome.indicators import (
    MAX_RESULT_PREVIEW_CHARS,
    clip_preview_lines,
    highlight_code_by_path,
    highlight_diff,
    highlight_python_code,
    parse_json_mapping,
    render_unified_diff,
    styled,
    truncate_preview,
)
from py_agent.interfaces.tui.keys.hotkeys import shortcut

MAX_RESULT_PREVIEW_LINES = 3
MAX_COLLAPSED_CODE_LINES, MAX_COLLAPSED_LINE_CHARS = 3, 120
MAX_INLINE_ARGS_CHARS, WRITE_PREVIEW_LINES, DIFF_COLLAPSED_LINES = 100, 4, 6
READ_PREVIEW_LINES, SHELL_TAIL_LINES = 3, 4


def format_tool_result_content(content: str | Sequence[ContentPart]) -> str:
    """Convert AG-UI 1.0 string or multimodal tool results into display text."""
    if isinstance(content, str):
        return content
    return "\n".join(
        p.text if isinstance(p, TextPart) else f"[{p.type} attachment]" for p in content
    )


def str_arg(parsed: dict[str, object], *keys: str) -> str:
    """Return the first non-empty stripped string value for any of `keys`."""
    for key in keys:
        if isinstance((val := parsed.get(key)), str) and len(val.strip()) > 0:
            return val.strip()
    return ""


def _line_range(parsed: dict[str, object]) -> str:
    keys = ("start_line", "end_line", "offset", "limit")
    nums = {k: v for k in keys if isinstance((v := parsed.get(k)), int) and not isinstance(v, bool)}
    if "start_line" in nums:
        s, e = nums["start_line"], nums.get("end_line")
        return f":{s}-{e}" if e is not None else f":{s}"
    if "offset" in nums:
        o, lim = nums["offset"], nums.get("limit")
        return f":{o}-{o + lim - 1}" if lim is not None else f":{o}"
    return ""


def _verb_target(verb: str, target: str) -> Content:
    if len(target) == 0:
        return styled(verb, "bold #c0caf5")
    return Content.assemble(styled(f"{verb} ", "bold #c0caf5"), styled(target, "bold #7aa2f7"))


def _fs_header(tool_name: str, parsed: dict[str, object]) -> Content | None:
    if tool_name in {"edit_file", "write_file"}:
        verb = "edit" if tool_name == "edit_file" else "write"
        return _verb_target(verb, str_arg(parsed, "path", "file_path"))
    if tool_name == "read_file":
        return _verb_target("read", f"{str_arg(parsed, 'path', 'file_path')}{_line_range(parsed)}")
    if tool_name == "list_files":
        return _verb_target("list", str_arg(parsed, "path", "directory", "glob") or ".")
    if tool_name != "grep":
        return None
    pat = str_arg(parsed, "pattern", "query", "regex")
    tgt = str_arg(parsed, "path", "directory", "glob")
    if len(pat) == 0:
        return _verb_target("grep", tgt)
    parts = [styled("grep ", "bold #c0caf5"), styled(f"/{pat}/", "#e0af68")]
    if len(tgt) > 0:
        parts.extend([styled(" in ", "#565f89"), styled(tgt, "bold #7aa2f7")])
    return Content.assemble(*parts)


def with_hint(body: Content, hint: str) -> Content:
    """Append a muted hint suffix to a Content block."""
    hint = hint.replace("ctrl+o", shortcut("app.tools.expand").lower())
    return Content.assemble(body, styled(hint, "#565f89"))


def _clip_code_block(text: str, *, expanded: bool, is_python: bool) -> Content:
    stripped = text.strip()
    if expanded:
        return highlight_python_code(stripped) if is_python else styled(stripped, "#a9b1d6")
    clipped, omitted, wide = clip_preview_lines(
        stripped.splitlines(), MAX_COLLAPSED_CODE_LINES, max_chars=MAX_COLLAPSED_LINE_CHARS
    )
    rendered = highlight_python_code(clipped) if is_python else styled(clipped, "#a9b1d6")
    if omitted > 0:
        return with_hint(rendered, f"\n… (+{omitted} lines · ctrl+o to expand)")
    if wide:
        return with_hint(rendered, " (ctrl+o to expand)")
    return rendered


def _code_or_shell_header(
    tool_name: str, parsed: dict[str, object], *, expanded: bool, code_preview: bool
) -> Content:
    if tool_name == "run_code":
        title, code = styled("codemode", "bold #c0caf5"), parsed.get("code")
        if not code_preview:
            return with_hint(title, "  (code hidden · ctrl+o to show)")
        if isinstance(code, str) and len(code.strip()) > 0:
            body = _clip_code_block(code, expanded=expanded, is_python=True)
            return Content.assemble(title, Content("\n"), body)
        return title
    title, command = styled("shell", "bold #c0caf5"), parsed.get("command")
    if isinstance(command, str) and len(command.strip()) > 0:
        body = _clip_code_block(f"$ {command.strip()}", expanded=expanded, is_python=False)
        return Content.assemble(title, Content("\n"), body)
    return title


def build_header_content(
    tool_name: str,
    raw_args: str,
    *,
    expanded: bool = False,
    code_preview: bool = True,
    parsed: dict[str, object] | None = None,
) -> Content:
    """Build the styled header block for Code Mode, shell, FS, subagent, or generic tools."""
    parsed = parse_json_mapping(raw_args) if parsed is None else parsed
    if (fs_hdr := _fs_header(tool_name, parsed)) is not None:
        return fs_hdr
    if tool_name in {"run_code", "shell"}:
        return _code_or_shell_header(
            tool_name, parsed, expanded=expanded, code_preview=code_preview or expanded
        )
    if len(parsed) == 0:
        return styled(tool_name, "bold #c0caf5")
    items = [f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in list(parsed.items())[:4]]
    joined = " ".join(items)
    clipped = joined if len(joined) <= MAX_INLINE_ARGS_CHARS else f"{joined[:99]}…"
    return Content.assemble(styled(tool_name, "bold #c0caf5"), styled(f" {clipped}", "#a9b1d6"))


def nested_edit_lines(edits: object) -> list[str]:
    """Render each exact replacement separately, without invented file line numbers."""
    if not isinstance(edits, list):
        return []
    lines: list[str] = []
    for edit in edits:
        if not isinstance(edit, dict):
            continue
        old, new = edit.get("old_text"), edit.get("new_text")
        if not isinstance(old, str) or not isinstance(new, str):
            continue
        diff = difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="")
        for line in list(diff)[2:]:
            if line.startswith("@@"):
                if lines:
                    lines.append("...")
            else:
                lines.append(line)
    return lines


def nested_edit_body(lines: list[str], *, expanded: bool) -> Content:
    """Keep collapsed edits short while preserving colour and the expansion key."""
    if not lines:
        return Content("")
    if expanded or len(lines) <= DIFF_COLLAPSED_LINES:
        return with_hint(highlight_diff(lines), "\nLine numbers unavailable")
    return with_hint(
        highlight_diff(lines[:DIFF_COLLAPSED_LINES]),
        f"\n(+{len(lines) - DIFF_COLLAPSED_LINES} more lines · ctrl+o to expand)"
        "\nLine numbers unavailable",
    )


def render_edit_or_write(
    tool_name: str, parsed: dict[str, object], *, expanded: bool
) -> Content | None:
    """Render colored unified diffs for `edit_file` or syntax previews for `write_file`."""
    path, result = str_arg(parsed, "path", "file_path"), None
    if tool_name == "edit_file":
        replacements = parsed.get("replacements")
        if isinstance(replacements, list) and replacements:
            old_parts, new_parts = [], []
            for item in replacements:
                if isinstance(item, dict):
                    old_parts.append(str(item.get("old_text", item.get("old_string", ""))))
                    new_parts.append(str(item.get("new_text", item.get("new_string", ""))))
            parsed = {**parsed, "old_text": "\n".join(old_parts), "new_text": "\n".join(new_parts)}
        pairs = (("old_string", "new_string"), ("target", "replacement"), ("old_text", "new_text"))
        for old_k, new_k in pairs:
            old_v, new_v = parsed.get(old_k), parsed.get(new_k)
            if isinstance(old_v, str) and isinstance(new_v, str):
                limit = None if expanded else DIFF_COLLAPSED_LINES
                diff, total = render_unified_diff(old_v, new_v, path=path, max_lines=limit)
                if total > 0:
                    hint = f"\n({total} lines · ctrl+o to collapse)"
                    show_hint = expanded and total > DIFF_COLLAPSED_LINES
                    result = with_hint(diff, hint) if show_hint else diff
                break
    elif tool_name == "write_file" and isinstance(parsed.get("content"), str):
        raw = str(parsed["content"])
        lines = raw.splitlines()
        total = len(lines)
        if not expanded and total > WRITE_PREVIEW_LINES:
            clipped, omitted, _ = clip_preview_lines(
                lines, WRITE_PREVIEW_LINES, max_chars=MAX_COLLAPSED_LINE_CHARS
            )
            code = highlight_code_by_path(clipped, path)
            result = with_hint(code, f"\n(+{omitted} more lines, {total} total · ctrl+o to expand)")
        else:
            code = highlight_code_by_path(truncate_preview(raw, MAX_RESULT_PREVIEW_CHARS), path)
            hint = f"\n({total} lines · ctrl+o to collapse)"
            result = with_hint(code, hint) if total > WRITE_PREVIEW_LINES else code
    return result


def _render_shell_result(lines: list[str], preview: str, *, expanded: bool) -> Content:
    total = len(lines)
    if expanded:
        out = Content(preview)
        hint = f"\n({total} lines · ctrl+o to collapse)"
        return with_hint(out, hint) if total > SHELL_TAIL_LINES else out
    clipped, omitted, wide = clip_preview_lines(
        lines, SHELL_TAIL_LINES, max_chars=MAX_COLLAPSED_LINE_CHARS, tail=True
    )
    if omitted > 0:
        head = styled(
            f"… {omitted} earlier lines · {shortcut('app.tools.expand').lower()} to expand\n",
            "#565f89",
        )
        return Content.assemble(head, Content(clipped))
    return with_hint(Content(clipped), "\n… (ctrl+o to expand)") if wide else Content(clipped)


def _render_read_result(lines: list[str], preview: str, path: str, *, expanded: bool) -> Content:
    total = len(lines)
    unit = "line" if total == 1 else "lines"
    if expanded:
        return with_hint(
            highlight_code_by_path(preview, path),
            f"\n({total} {unit} · ctrl+o to collapse)",
        )
    clipped, omitted, _ = clip_preview_lines(
        lines, READ_PREVIEW_LINES, max_chars=MAX_COLLAPSED_LINE_CHARS
    )
    pfx = "… " if omitted > 0 else ""
    return with_hint(Content(clipped), f"\n{pfx}({total} {unit} · ctrl+o to expand)")


def render_result_body(
    tool_name: str, full_result: str, path: str, *, expanded: bool, err: bool
) -> Content:
    """Render tight collapsed or full expanded output for shell, read_file, or generic tools."""
    lines = full_result.splitlines()
    preview = truncate_preview(full_result, MAX_RESULT_PREVIEW_CHARS)
    if tool_name == "shell":
        return _render_shell_result(lines, preview, expanded=expanded)
    if (
        tool_name == "run_code"
        and err
        and not expanded
        and "Traceback (most recent call last):" in lines
    ):
        return with_hint(Content(lines[-1]), "\n(ctrl+o for traceback)")
    if tool_name == "read_file" and not err:
        return _render_read_result(lines, preview, path, expanded=expanded)
    if expanded:
        p_lines = preview.splitlines()
        out = Content(preview)
        hint = f"\n({len(p_lines)} lines · ctrl+o to collapse)"
        return with_hint(out, hint) if len(p_lines) > MAX_RESULT_PREVIEW_LINES else out
    clipped, omitted, wide = clip_preview_lines(
        lines, MAX_RESULT_PREVIEW_LINES, max_chars=MAX_COLLAPSED_LINE_CHARS
    )
    if omitted > 0:
        return with_hint(Content(clipped), f"\n… ({omitted} more lines · ctrl+o to expand)")
    return with_hint(Content(clipped), "\n… (ctrl+o to expand)") if wide else Content(clipped)
