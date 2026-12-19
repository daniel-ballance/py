"""Web citations shared by streamed and restored assistant messages."""

from collections.abc import Mapping
from typing import TypedDict
from urllib.parse import urlsplit

SOURCES = "py.sources"


class WebSource(TypedDict):
    url: str
    title: str


def web_source(url: object, title: object) -> WebSource | None:
    """Accept plain web addresses and keep titles to a single line."""
    if not isinstance(url, str) or not url.isprintable() or any(c.isspace() for c in url):
        return None
    try:
        address = urlsplit(url)
        if (
            address.scheme not in {"https", "http"}
            or address.hostname is None
            or address.username is not None
        ):
            return None
    except ValueError:
        return None
    label = " ".join(title.split()) if isinstance(title, str) else ""
    return WebSource(url=url, title="".join(c for c in label if c.isprintable()))


def read_sources(metadata: Mapping[str, object] | None) -> list[WebSource]:
    """Validate citation metadata at the interface boundary, including remote sessions."""
    raw = (metadata or {}).get(SOURCES)
    if not isinstance(raw, list):
        return []
    return [
        source
        for item in raw
        if isinstance(item, dict)
        and (source := web_source(item.get("url"), item.get("title"))) is not None
    ]


def source_text(metadata: Mapping[str, object] | None) -> str:
    """Append a plain source list to a CLI reply or transcript export."""
    sources = read_sources(metadata)
    if not sources:
        return ""
    return "\n\nSources\n" + "\n".join(f"{i}. {src['url']}" for i, src in enumerate(sources, 1))
