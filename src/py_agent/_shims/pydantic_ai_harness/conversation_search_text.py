"""SHIM(pydantic-ai-harness): Split `search_conversation_history`'s text result into its hits.

The tool returns one string: a `Found <n> match(es)` header, then hits joined by `---` lines, each
a position line followed by the message text or `Tool [<name>]: <payload>`. The harness has no
structured form of the hits, so recall cards find them by that text.

Remove when: review-by: 2027-06-01
"""

import re

_POSITION = re.compile(r"^\[\d+\] ")
_TOOL = re.compile(r"^Tool(?: Call)? \[([^]]+)\]: (.*)", re.DOTALL)


def search_hits(result: str) -> list[str]:
    """Return each hit of a conversation search result, without the header."""
    sections = result.partition("\n\n")[2]
    return sections.split("\n\n---\n\n") if sections else []


def hit_body(section: str) -> tuple[str | None, str]:
    """Return a hit's tool name and payload, or None and its message text."""
    text = _POSITION.sub("", section.partition("\n")[2])
    tool = _TOOL.match(text)
    if tool is None:
        return None, text
    name, payload = tool.groups()
    return name, payload
