"""Project stored model prompts as user text and separate attachment context."""

import re
from html import unescape

from ag_ui.core import TextPart, UserMessage

from py_agent.plugins.workspace_files import referenced_paths

_HEADER = re.compile(r'\n\n<referenced_file path="([^"\n]+)">\n')
_CLOSE = "\n</referenced_file>"
_SHELL = re.compile(r"\n\(exit code: -?\d+\)\n\n")


def _visible_text(text: str, context: dict[str, object]) -> str:
    headers = list(_HEADER.finditer(text)) if text.endswith(_CLOSE) else []
    prompt = text[: headers[0].start()] if headers else text
    if prompt.startswith("[User shell command on the TUI client]\n"):
        ends = list(_SHELL.finditer(prompt))
        if ends:
            boundary = ends[-1].end()
            context["shell"] = text[:boundary]
            prompt = prompt[boundary:]
    if not headers or not referenced_paths(prompt):
        return prompt + text[headers[0].start() :] if headers else prompt
    files = []
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        if not text.endswith(_CLOSE, header.end(), end):
            return text
        files.append(
            {"path": unescape(header[1]), "content": text[header.end() : end - len(_CLOSE)]}
        )
    context["files"] = files
    return prompt


def project_user_prompt(message: UserMessage) -> None:
    """Keep the model history intact while all replay clients see the submitted text."""
    context: dict[str, object] = {}
    if isinstance(message.content, str):
        message.content = _visible_text(message.content, context)
    else:
        for part in message.content:
            if isinstance(part, TextPart):
                part.text = _visible_text(part.text, context)
    if context:
        message.metadata = {**(message.metadata or {}), "py.prompt_context": context}
