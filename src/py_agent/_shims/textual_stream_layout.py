"""SHIM(textual): Keep streaming layout O(visible) and avoid echo reflows in Textual 8.2.

Two gaps in Textual 8.2.0 make every streamed height change scale linearly with total
transcript history and run multiple redundant full-tree layouts:
1. `Compositor.reflow` runs `_arrange_root(..., visible_only=False)` across every off-screen
   widget even when the screen size did not change, and forgets to clear
   `_full_map_invalidated` after setting `_full_map`, causing the immediately following paint
   to rebuild `_full_map` a second time.
2. `Screen._refresh_layout` calls `Widget._size_updated(..., layout=True)`, which assigns the
   `layout=True` reactive `virtual_size` on every resized widget and schedules a second,
   zero-change echo `_refresh_layout` on the next idle tick.

`StreamingCompositor` does visible-only incremental reflow on same-size updates (leaving
on-demand `full_map` lazy for off-screen lookups such as prompt navigation) and clears
`_full_map_invalidated` on full reflows. `StreamingScreen` clears the echo layout flag on
widgets whose scrollbar visibility did not change during `_refresh_layout`.

Remove when: review-by: 2027-06-01
"""

from typing import override

from textual import errors
from textual._compositor import Compositor, MapGeometry, ReflowResult
from textual.app import App
from textual.geometry import Size
from textual.screen import Screen
from textual.widget import Widget

_PENDING_LAYOUT_ERR = "Widget is not yet laid out"


def _layout_pending(widget: Widget) -> bool:
    return bool(getattr(widget, "_layout_required", False))


class StreamingCompositor(Compositor):
    """Compositor that performs O(visible) same-size reflows and clears map invalidation."""

    @override
    def find_widget(self, widget: Widget) -> MapGeometry:
        if self.root is None:
            return super().find_widget(widget)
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
        return self._reflow_same_size(parent, size)

    def _reflow_same_size(self, parent: Widget, size: Size) -> ReflowResult:
        self._cuts = None
        self._layers = None
        self._layers_visible = None
        self._visible_widgets = None
        self._full_map_invalidated = True
        self.root = parent
        self.size = size

        old_map = self._visible_map if self._visible_map is not None else self._full_map
        old_widgets = old_map.keys()

        new_map, widgets = self._arrange_root(parent, size, visible_only=True)
        new_widgets = new_map.keys()

        shown_widgets = new_widgets - old_widgets
        hidden_widgets = {
            widget
            for widget in self.widgets - widgets
            if not widget.is_mounted or not widget.display
        }

        self._visible_map = new_map
        self.widgets = widgets

        changes = new_map.items() ^ old_map.items()
        common_widgets = old_widgets & new_widgets

        screen_region = size.region
        if screen_region not in self._dirty_regions:
            regions = {
                region
                for region in (
                    geometry.clip.intersection(geometry.region) for _, geometry in changes
                )
                if region
            }
            self._dirty_regions.update(regions)

        resized_widgets = {
            widget
            for widget, (region, *_) in changes
            if widget in common_widgets and old_map[widget].region.size != region.size
        }
        return ReflowResult(
            hidden=hidden_widgets,
            shown=shown_widgets,
            resized=resized_widgets,
        )


class StreamingScreen(Screen[object]):
    """Default screen backed by `StreamingCompositor` without echo `virtual_size` reflows."""

    def __init__(self, *, screen_id: str | None = None) -> None:
        super().__init__(id=screen_id)
        self._compositor = StreamingCompositor()

    @override
    def _refresh_layout(self, size: Size | None = None, scroll: bool = False) -> None:
        clean_before: set[Widget] = set()
        prev_scroll: dict[Widget, tuple[bool, bool]] = {}
        for widget, _ in self._compositor.layers:
            if not _layout_pending(widget):
                clean_before.add(widget)
            if widget.is_scrollable:
                prev_scroll[widget] = (
                    widget.show_vertical_scrollbar,
                    widget.show_horizontal_scrollbar,
                )
        super()._refresh_layout(size=size, scroll=scroll)
        for widget, _ in self._compositor.layers:
            if widget not in clean_before or not _layout_pending(widget):
                continue
            if widget.is_scrollable:
                current = (widget.show_vertical_scrollbar, widget.show_horizontal_scrollbar)
                if prev_scroll.get(widget) != current:
                    continue
            vars(widget)["_layout_required"] = False


class StreamingApp(App[str | None]):
    """App base installing `StreamingScreen` as the default screen."""

    @override
    def get_default_screen(self) -> Screen[object]:
        return StreamingScreen(screen_id="_default")
