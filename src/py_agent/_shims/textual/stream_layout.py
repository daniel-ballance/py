"""SHIM(textual): Use Textual's visible reflow for streamed changes at a fixed screen size.

Textual 8.2 limits reflow to visible widgets when scrolling, but walks the entire
transcript on a layout change. Adapt the scroll path to return the show, hide and
resize events expected by Screen, keeping off-screen geometry available on demand.
A full layout on resize also marks the recomputed map valid to avoid a second pass.
Every scroll step asks for the geometry of scrollbars that are hidden or zero cells wide.
They are in no map, so answer directly instead of arranging the whole transcript to find out.

Retire once Textual supports incremental layout on content changes.
Remove when: review-by: 2027-06-01
"""

from typing import override

from textual import errors
from textual._compositor import Compositor, CompositorMap, MapGeometry, ReflowResult
from textual.app import App
from textual.geometry import Size
from textual.screen import Screen
from textual.scrollbar import ScrollBar
from textual.widget import Widget

_PENDING_LAYOUT_ERR = "Widget is not yet laid out"
_NOT_IN_LAYOUT_ERR = "Widget is not in layout"


def _layout_pending(widget: Widget) -> bool:
    return bool(getattr(widget, "_layout_required", False))


def _unshown_scrollbar(widget: Widget) -> bool:
    owner = widget.parent
    if not isinstance(widget, ScrollBar) or not isinstance(owner, Widget):
        return False
    size = owner.scrollbar_size_vertical if widget.vertical else owner.scrollbar_size_horizontal
    return size == 0


class StreamingCompositor(Compositor):
    """Use the visible scroll path for same-size layout updates."""

    @property
    @override
    def full_map(self) -> CompositorMap:
        """Preserve the last drawn regions while answering off-screen geometry requests."""
        visible = self._visible_map
        geometry = super().full_map
        self._visible_map = visible
        return geometry

    @override
    def find_widget(self, widget: Widget) -> MapGeometry:
        if self.root is None:
            return super().find_widget(widget)
        if _unshown_scrollbar(widget):
            raise errors.NoWidget(_NOT_IN_LAYOUT_ERR)
        if (
            self._full_map_invalidated
            and self._visible_map is not None
            and widget not in self._visible_map
            and widget not in self.widgets
            and not widget.outer_size
            and (_layout_pending(self.root) or _layout_pending(widget))
        ):
            raise errors.NoWidget(_PENDING_LAYOUT_ERR)
        return super().find_widget(widget)

    @override
    def reflow(self, parent: Widget, size: Size) -> ReflowResult:
        initial_or_resize = (
            self.root is None
            or size != self.size
            or (self._visible_map is None and not self._full_map)
        )
        if initial_or_resize:
            result = super().reflow(parent, size)
            self._full_map_invalidated = False
            return result
        if self._visible_map is None:
            self._visible_map = self._full_map
        previous = self._visible_map
        widgets = self.widgets
        shown = super().reflow_visible(parent, size)
        hidden = {
            widget
            for widget in widgets - self.widgets
            if not widget.is_mounted or not widget.display
        }
        current = self._visible_map
        resized = {
            widget
            for widget in previous.keys() & current.keys()
            if previous[widget].region.size != current[widget].region.size
        }
        return ReflowResult(hidden=hidden, shown=shown, resized=resized)


class StreamingScreen(Screen[object]):
    """Default screen backed by StreamingCompositor."""

    def __init__(self, *, screen_id: str | None = None) -> None:
        super().__init__(id=screen_id)
        self._compositor = StreamingCompositor()


class StreamingApp(App[str | None]):
    """App base installing `StreamingScreen` as the default screen."""

    @override
    def get_default_screen(self) -> Screen[object]:
        return StreamingScreen(screen_id="_default")
