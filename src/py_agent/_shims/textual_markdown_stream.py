"""SHIM(textual): Keep simple Markdown lists and quotes mounted while they stream.

Markdown.append reparses the open block. Textual replaces an entire list or quote even if
only the last paragraph changed. Its private update hook and pending child blocks let us
reuse existing paragraphs. Textual still composes all new rows and handles nested blocks,
type changes, and wider ordered-list markers itself. Textual derives CSS from the first
widget base, so the stock Markdown widget must come first in each subclass.

Remove when: review-by: 2027-06-01
"""

from textual.content import Content
from textual.widgets._markdown import (
    MarkdownBlock,
    MarkdownBlockQuote,
    MarkdownBulletList,
    MarkdownListItem,
    MarkdownOrderedList,
    MarkdownOrderedListItem,
    MarkdownParagraph,
    MarkdownUnorderedListItem,
)


class _Item(MarkdownListItem):
    def paragraph(self) -> MarkdownBlock | None:
        return self._blocks[0] if len(self._blocks) == 1 else None


class _BulletItem(MarkdownUnorderedListItem, _Item):
    pass


class _NumberItem(MarkdownOrderedListItem, _Item):
    pass


class _StreamingBlock(MarkdownBlock):
    def paragraphs(self) -> list[MarkdownParagraph]:
        result = []
        for item in self._blocks:
            paragraph = item.paragraph() if isinstance(item, _Item) else item
            if not isinstance(paragraph, MarkdownParagraph) or not isinstance(
                paragraph.content, Content
            ):
                return []
            result.append(paragraph)
        return result

    def renumber(self, count: int) -> bool:
        if not isinstance(self, MarkdownOrderedList):
            return False
        first = self._blocks[0]
        start = (
            int(first.bullet)
            if isinstance(first, MarkdownListItem) and first.bullet.isdecimal()
            else 1
        )
        return len(str(start + count - 1)) != len(str(start + len(self._blocks) - 1))

    async def _update_from_block(self, block: MarkdownBlock) -> None:
        if not isinstance(block, type(self)) or not await self.extend_block(block):
            await super()._update_from_block(block)

    async def extend_block(self, incoming: _StreamingBlock) -> bool:
        paragraphs = incoming.paragraphs()
        count = len(self.children)
        if not paragraphs or count > len(paragraphs) or incoming.renumber(count):
            return False
        existing = list(self.query(MarkdownBlock))
        if len(existing) != count or not all(isinstance(p, MarkdownParagraph) for p in existing):
            return False
        self._copy_context(incoming)
        for old, new in zip(existing, paragraphs[:count], strict=True):
            old.source_range = new.source_range
            if isinstance(new.content, Content) and old.content != new.content:
                old.set_content(new.content)
        if count < len(paragraphs):
            await self.mount_all(list(incoming.compose())[count:])
        return True


class StreamingBullets(MarkdownBulletList, _StreamingBlock):
    pass


class StreamingNumbers(MarkdownOrderedList, _StreamingBlock):
    pass


class StreamingQuote(MarkdownBlockQuote, _StreamingBlock):
    pass


STREAM_BLOCKS = {
    "bullet_list_open": StreamingBullets,
    "ordered_list_open": StreamingNumbers,
    "blockquote_open": StreamingQuote,
    "list_item_ordered_open": _NumberItem,
    "list_item_unordered_open": _BulletItem,
}
