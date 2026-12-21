"""An expandable source list attached to one assistant reply."""

from collections.abc import Mapping

from textual.containers import VerticalScroll
from textual.content import Content
from textual.widgets import Static

from py_agent.interfaces.tui.chrome.indicators import styled
from py_agent.protocol.sources import WebSource, read_sources


class SourceList(Static):
    def __init__(self, sources: list[WebSource], *, expanded: bool = False) -> None:
        super().__init__("", classes="notice-card", markup=False)
        self.sources = sources
        self.set_expanded(expanded=expanded)

    def set_expanded(self, *, expanded: bool) -> None:
        self._expanded = expanded
        marker = "▾" if expanded else "▸"
        rows = [styled(f"{marker} Sources · {len(self.sources)}", "bold #7aa2f7")]
        if expanded:
            for index, source in enumerate(self.sources, 1):
                title, url = source["title"], source["url"]
                rows.append(Content(f"  {index}. {title or url}"))
                if title and title != url:
                    rows.append(styled(f"     {url}", "#7aa2f7"))
        self.update(Content("\n").join(rows))

    def on_click(self) -> None:
        self.set_expanded(expanded=not self._expanded)


def source_lists(
    metadata: Mapping[str, object] | None, *, expanded: bool = False
) -> list[SourceList]:
    sources = read_sources(metadata)
    return [SourceList(sources, expanded=expanded)] if sources else []


async def mount_sources(
    transcript: VerticalScroll, metadata: Mapping[str, object] | None, *, expanded: bool = False
) -> None:
    await transcript.mount_all(source_lists(metadata, expanded=expanded))
