"""SHIM(textual): Keep streamed Markdown paragraphs, lists, quotes, and tables incremental.

Markdown.append reparses the open block. Textual replaces entire lists, quotes, and the last
row of tables on every append, and calls Static.update(..., layout=True) on every paragraph
even when the wrapped height did not change. Its private update hook and pending child blocks
let us reuse existing rows/cells and skip layout when dimensions are unchanged. Textual derives
CSS from the first widget base, so the stock Markdown widget must come first in each subclass.

Remove when: review-by: 2027-06-01
"""

from textual.content import Content
from textual.css.query import NoMatches
from textual.widgets._markdown import (
    MarkdownBlock,
    MarkdownBlockQuote,
    MarkdownBulletList,
    MarkdownListItem,
    MarkdownOrderedList,
    MarkdownOrderedListItem,
    MarkdownTable,
    MarkdownTableCellContents,
    MarkdownTableContent,
    MarkdownUnorderedListItem,
)
from textual.widgets._markdown import MarkdownParagraph as _MarkdownParagraph


def _same_content(left: object, right: object) -> bool:
    if isinstance(left, Content) and isinstance(right, Content):
        return left.plain == right.plain and left.spans == right.spans
    return isinstance(left, str) and isinstance(right, str) and left == right


def _unchanged_height(widget: MarkdownBlock, content: Content) -> bool:
    if not widget.is_mounted or not widget.display:
        return False
    outer, styles = widget.outer_size, widget.styles
    gutter = styles.gutter
    width, height = outer.width - gutter.width, outer.height - gutter.height
    width_auto = styles.width is not None and styles.width.is_auto
    return (
        width > 0
        and height > 0
        and not width_auto
        and content.get_height(styles.get_rules(), width) == height
    )


class MarkdownParagraph(_MarkdownParagraph):
    """Skip unchanged updates and full-screen layout passes when wrapped height is unchanged."""

    def set_content(self, content: Content) -> None:
        self._content = content
        if _same_content(self.content, content):
            return
        self.update(content, layout=not _unchanged_height(self, content))


class _Item(MarkdownListItem):
    def paragraph(self) -> MarkdownBlock | None:
        return self._blocks[0] if len(self._blocks) == 1 else None


class _BulletItem(MarkdownUnorderedListItem, _Item):
    pass


class _NumberItem(MarkdownOrderedListItem, _Item):
    pass


class _StreamingBlock(MarkdownBlock):
    def paragraphs(self) -> list[_MarkdownParagraph]:
        result = []
        for item in self._blocks:
            paragraph = item.paragraph() if isinstance(item, _Item) else item
            if not isinstance(paragraph, _MarkdownParagraph) or not isinstance(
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
        if len(existing) != count or not all(isinstance(p, _MarkdownParagraph) for p in existing):
            return False
        self._copy_context(incoming)
        for old, new in zip(existing, paragraphs[:count], strict=True):
            old.source_range = new.source_range
            if isinstance(new.content, Content) and not _same_content(old.content, new.content):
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


def _update_table_cell(cell: MarkdownTableCellContents, content: Content) -> None:
    if _same_content(cell.content, content):
        return
    layout = True
    if cell.is_mounted and cell.display:
        outer, styles = cell.outer_size, cell.styles
        gutter = styles.gutter
        width, height = outer.width - gutter.width, outer.height - gutter.height
        if width > 0 and height > 0:
            rules = styles.get_rules()
            old = cell.content
            old_opt = old.get_optimal_width(rules, width) if isinstance(old, Content) else width
            new_opt = content.get_optimal_width(rules, width)
            fits_width = new_opt <= width and not (old_opt >= width and new_opt < old_opt)
            if fits_width and content.get_height(rules, width) == height:
                layout = False
    cell.update(content, layout=layout)
    cell.tooltip = content.plain


class StreamingTable(MarkdownTable):
    """Update the trailing table row in place instead of removing and remounting its cells."""

    def table_data(self) -> tuple[list[Content], list[list[Content]]]:
        return self._get_headers_and_rows()

    async def _update_from_block(self, block: MarkdownBlock) -> None:
        if isinstance(block, StreamingTable) and await self._extend_table(block):
            return
        await super()._update_from_block(block)

    async def _extend_table(self, incoming: StreamingTable) -> bool:
        try:
            table_content = self.query_one(MarkdownTableContent)
        except NoMatches:
            return False
        if not table_content.rows or not self._rows:
            return False
        new_headers, new_rows = incoming.table_data()
        if len(new_headers) != len(self._headers) or len(new_rows) < len(self._rows):
            return False
        if any(not _same_content(a, b) for a, b in zip(self._headers, new_headers, strict=True)):
            return False
        last_idx = len(self._rows)
        existing_cells = [
            widget
            for widget in table_content.query_children(f".cell.row{last_idx}")
            if isinstance(widget, MarkdownTableCellContents)
        ]
        if len(existing_cells) != len(new_rows[last_idx - 1]):
            return False
        for cell_widget, new_cell in zip(existing_cells, new_rows[last_idx - 1], strict=True):
            _update_table_cell(cell_widget, new_cell)
        new_widgets: list[MarkdownTableCellContents] = []
        for row_index, row in enumerate(new_rows[last_idx:], last_idx + 1):
            for cell_index, cell in enumerate(row, 1):
                new_widgets.append(
                    MarkdownTableCellContents(
                        cell,
                        classes=f"row{row_index} cell",
                        name=f"cell{row_index}.{cell_index}",
                    ).with_tooltip(cell.plain)
                )
        self._rows = new_rows
        table_content.rows = new_rows
        table_content.last_row = len(new_rows)
        if new_widgets:
            table_content.styles.grid_size_columns = len(new_headers)
            await table_content.mount_all(new_widgets)
        return True


STREAM_BLOCKS = {
    "paragraph_open": MarkdownParagraph,
    "bullet_list_open": StreamingBullets,
    "ordered_list_open": StreamingNumbers,
    "blockquote_open": StreamingQuote,
    "table_open": StreamingTable,
    "list_item_ordered_open": _NumberItem,
    "list_item_unordered_open": _BulletItem,
}
