"""Interactive Textual modals for model selection, scoped model cycling, and thinking effort."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from py_agent.config.providers import canonical_model_spec, provider_label
from py_agent.interfaces.tui.chrome import format_token_count, model_display_name
from py_agent.interfaces.tui.model_choices import (
    cycle_scoped_model,
    fuzzy_match_score,
    model_details,
    resolve_model_query,
    resolve_scoped,
)
from py_agent.protocol import ModelCatalogEntry

__all__ = ["cycle_scoped_model", "fuzzy_match_score", "resolve_model_query"]

type _Catalog = Sequence[ModelCatalogEntry]
type _StrSeq = Sequence[str]


@dataclass(frozen=True, slots=True)
class ModelSelectionResult:
    spec: str
    save_default: bool = False
    reasoning_levels: tuple[str, ...] = ()
    fast_mode: bool | None = None


@dataclass(frozen=True, slots=True)
class ThinkingSelectionResult:
    """Selection outcome returned by ThinkingPickerModal."""

    level: str
    save_default: bool = False


class _ScopeSearchInput(Input):
    async def _on_key(self, event: events.Key) -> None:
        if event.key == "space" and not self.value:
            event.stop()
            event.prevent_default()
            self.post_message(self.Submitted(self, ""))


class _PickerBase[T](ModalScreen[T | None]):
    """Shared layout, OptionList navigation, and event plumbing for picker modals."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "dismiss_modal", "Close", priority=True),
        Binding("up", "navigate('up')", "Up", show=False, priority=True),
        Binding("down", "navigate('down')", "Down", show=False, priority=True),
        Binding("pageup", "navigate('page_up')", "PgUp", show=False, priority=True),
        Binding("pagedown", "navigate('page_down')", "PgDn", show=False, priority=True),
    ]
    _prefix: ClassVar[str]
    _hint: ClassVar[str]
    _placeholder: ClassVar[str] = ""
    _search_cls: ClassVar[type[Input]] = Input
    _title_text: str = ""
    _initial_query: str = ""

    def compose(self) -> ComposeResult:
        p = self._prefix
        with Vertical(id=f"{p}-dialog"):
            yield Static(self._title_text, id=f"{p}-title", classes="modal-title", markup=False)
            if self._placeholder:
                yield self._search_cls(
                    value=self._initial_query, placeholder=self._placeholder, id=f"{p}-search"
                )
            yield OptionList(id=f"{p}-list")
            if p == "model":
                yield Static("", id="model-details", markup=False)
            yield Static(self._hint, classes="modal-hint", markup=False)

    def on_mount(self) -> None:
        self._refresh(self._initial_query, initial=True)
        self.query_one(f"#{self._prefix}-{'search' if self._placeholder else 'list'}").focus()

    def _populate(
        self, rows: Sequence[tuple[str, str | Content]], highlight_id: str | None = None
    ) -> None:
        opt_list = self.query_one(f"#{self._prefix}-list", OptionList)
        opt_list.clear_options()
        hi = 0
        for idx, (opt_id, text) in enumerate(rows):
            prompt = text if isinstance(text, Content) else Content(text)
            opt_list.add_option(Option(prompt, id=opt_id))
            if highlight_id is not None and opt_id == highlight_id:
                hi = idx
        if rows:
            opt_list.highlighted = hi
        else:
            opt_list.add_option(Option(Content("No matches · keep typing or Esc"), disabled=True))

    def _refresh(self, query: str, *, initial: bool = False) -> None:
        _ = (query, initial)

    def on_input_changed(self, event: Input.Changed) -> None:
        self._refresh(event.value)

    @on(Input.Submitted)
    @on(OptionList.OptionSelected)
    def _handle_activate(self) -> None:
        self.action_activate("once")

    def action_activate(self, mode: str = "once") -> None:
        _ = mode

    def action_navigate(self, direction: str) -> None:
        ol = self.query_one(f"#{self._prefix}-list", OptionList)
        nav = {
            "up": ol.action_cursor_up,
            "down": ol.action_cursor_down,
            "page_up": ol.action_page_up,
            "page_down": ol.action_page_down,
        }
        if ol.option_count and (fn := nav.get(direction)):
            fn()

    def action_dismiss_modal(self) -> None:
        self.dismiss(None)


class ModelPickerModal(_PickerBase[ModelSelectionResult]):
    """Interactive searchable modal for choosing or saving the active model."""

    _prefix: ClassVar[str] = "model"
    _placeholder: ClassVar[str] = "Search models (e.g. opus, grok, gemini, astra)..."
    _hint: ClassVar[str] = (
        "Enter use now · Ctrl+S save as default · Tab scoped/all · ● current ★ scoped · Esc close"
    )
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+f", "toggle_fast", "Toggle Fast", priority=True),
        Binding("ctrl+s", "activate('save')", "Save default", priority=True),
        Binding("tab", "toggle_scope", "Scoped/All", priority=True),
    ]

    def __init__(
        self,
        models: _Catalog,
        current_model: str,
        *,
        scoped_models: _StrSeq = (),
        initial_query: str = "",
        fast_mode: bool | None = None,
    ) -> None:
        super().__init__()
        self._models = list(models)
        self._current = canonical_model_spec(current_model)
        self._speed: dict[str, bool | None] = {self._current: fast_mode}
        self._scoped = tuple(scoped_models)
        scoped = resolve_scoped(self._models, self._scoped) if self._scoped else []
        self._scoped_specs = {m.spec for m in scoped}
        self._scoped_only, self._initial_query = False, initial_query
        self._title_text = "Select Model (All)" if self._scoped else "Select Model"
        self._visible: list[ModelCatalogEntry] = []

    def _refresh(self, query: str, *, initial: bool = False) -> None:
        scoped = self._scoped_only and bool(self._scoped)
        pool = resolve_scoped(self._models, self._scoped) if scoped else self._models
        self._visible = resolve_model_query(query, pool)[1]
        rows: list[tuple[str, str | Content]] = []
        specs = self._scoped_specs
        # Align name, provider and capability columns; only the model name is bright.
        name_w = max((len(m.model_id) for m in self._visible), default=0)
        prov_w = max((len(provider_label(m.provider)) + 2 for m in self._visible), default=0)
        for m in self._visible:
            mark = "●" if m.spec == self._current else ("★" if m.spec in specs else " ")
            cw = m.context_window
            tail = f"{format_token_count(cw):>5}" if cw is not None and cw > 0 else "     "
            if m.reasoning_levels:
                tail += " think"
            if self._fast(m):
                tail += " · Fast*"
            provider = f"[{provider_label(m.provider)}]"
            rows.append(
                (
                    m.spec,
                    Content.assemble(
                        f"{mark} ",
                        (m.model_id.ljust(name_w), "bold"),
                        (f"  {provider.ljust(prov_w)}  {tail}", "#7a84a8"),
                    ),
                )
            )
        self._populate(rows, self._current if initial else None)
        self._show_details()

    def _highlighted(self) -> ModelCatalogEntry | None:
        index = self.query_one("#model-list", OptionList).highlighted
        return (
            self._visible[index] if index is not None and 0 <= index < len(self._visible) else None
        )

    def _fast(self, entry: ModelCatalogEntry) -> bool:
        choice = self._speed.get(entry.spec)
        return choice if choice is not None else entry.fast_mode

    @on(OptionList.OptionHighlighted)
    def _show_details(self) -> None:
        entry = self._highlighted()
        detail = model_details(entry, fast=self._fast(entry), picker=True) if entry else ""
        self.query_one("#model-details", Static).update(detail)

    def action_toggle_fast(self) -> None:
        if (entry := self._highlighted()) is None:
            return
        fast = self._fast(entry)
        if not fast and entry.fast_supported is not True and not entry.fast_mode:
            return
        self._speed[entry.spec] = None if (not fast) == entry.fast_mode else not fast
        options = self.query_one("#model-list", OptionList)
        index = options.highlighted
        self._refresh(self.query_one("#model-search", Input).value)
        options.highlighted = index
        self._show_details()

    def action_activate(self, mode: str = "once") -> None:
        if (m := self._highlighted()) is not None:
            self.dismiss(
                ModelSelectionResult(
                    m.spec, mode == "save", tuple(m.reasoning_levels), self._speed.get(m.spec)
                )
            )

    def action_toggle_scope(self) -> None:
        if not self._scoped:
            return
        self._scoped_only = not self._scoped_only
        self._title_text = f"Select Model ({'Scoped' if self._scoped_only else 'All'})"
        self.query_one("#model-title", Static).update(self._title_text)
        q = self.query_one("#model-search", Input).value
        self._refresh(q, initial=not q.strip())


class ScopedModelsModal(_PickerBase[list[str]]):
    """Interactive modal for toggling and ordering Ctrl+P scoped cycle models."""

    _prefix: ClassVar[str] = "scoped"
    _placeholder: ClassVar[str] = "Filter models..."
    _search_cls: ClassVar[type[Input]] = _ScopeSearchInput
    _hint: ClassVar[str] = (
        "Enter toggle · Ctrl+S save · Ctrl+A all · Ctrl+X clear · Ctrl+P provider · Alt+↑/↓ reorder"
    )
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+s", "activate('save')", "Save", priority=True),
        Binding("ctrl+a", "scope_batch('all')", "Enable All", priority=True),
        Binding("ctrl+x", "scope_batch('clear')", "Clear", priority=True),
        Binding("ctrl+p", "scope_batch('provider')", "Toggle Provider", priority=True),
        Binding("alt+up", "reorder(-1)", "Move Up", priority=True),
        Binding("alt+down", "reorder(1)", "Move Down", priority=True),
        Binding("space", "activate('once')", "Toggle", show=False),
    ]

    def __init__(self, models: _Catalog, scoped_models: _StrSeq) -> None:
        super().__init__()
        self._models = list(models)
        init = resolve_scoped(self._models, scoped_models) if scoped_models else []
        self._enabled, self._title_text, self._visible = [m.spec for m in init], "Scoped Models", []

    def _refresh(self, query: str, *, initial: bool = False, preserve: str | None = None) -> None:
        _ = initial
        cands = resolve_model_query(query, self._models)[1]
        by_spec, en_set = {m.spec: m for m in cands}, set(self._enabled)
        self._visible = [
            *(by_spec[s] for s in self._enabled if s in by_spec),
            *(m for m in cands if m.spec not in en_set),
        ]
        tags = {s: f"[✓] #{i:<2}" for i, s in enumerate(self._enabled, 1)}
        rows = [
            (m.spec, f"{tags.get(m.spec, '[ ]    ')} {m.model_id} [{m.provider}]")
            for m in self._visible
        ]
        self._populate(rows, preserve)

    def _cur(self) -> ModelCatalogEntry | None:
        idx = self.query_one("#scoped-list", OptionList).highlighted
        return self._visible[idx] if idx is not None and 0 <= idx < len(self._visible) else None

    def check_consume_key(self, key: str, character: str | None) -> bool:
        _ = character
        return key == "ctrl+p"

    def action_activate(self, mode: str = "once") -> None:
        if mode == "save":
            self.dismiss(list(self._enabled))
        elif (entry := self._cur()) is not None:
            if entry.spec in self._enabled:
                self._enabled.remove(entry.spec)
            else:
                self._enabled.append(entry.spec)
            self._refresh(self.query_one("#scoped-search", Input).value, preserve=entry.spec)

    def action_scope_batch(self, mode: str) -> None:
        cur = self._cur()
        if mode == "all":
            self._enabled.extend(m.spec for m in self._visible if m.spec not in self._enabled)
        elif mode == "clear":
            drop = {m.spec for m in self._visible}
            self._enabled = [s for s in self._enabled if s not in drop]
        elif mode == "provider" and cur is not None:
            specs = [m.spec for m in self._models if m.provider == cur.provider]
            if all(s in self._enabled for s in specs):
                self._enabled = [s for s in self._enabled if s not in set(specs)]
            else:
                self._enabled.extend(s for s in specs if s not in self._enabled)
        q = self.query_one("#scoped-search", Input).value
        self._refresh(q, preserve=cur.spec if cur else None)

    def action_reorder(self, delta: int) -> None:
        if (entry := self._cur()) is None or entry.spec not in self._enabled:
            return
        idx = self._enabled.index(entry.spec)
        if 0 <= (target := idx + delta) < len(self._enabled):
            self._enabled[idx], self._enabled[target] = self._enabled[target], self._enabled[idx]
            self._refresh(self.query_one("#scoped-search", Input).value, preserve=entry.spec)


class ThinkingPickerModal(_PickerBase[ThinkingSelectionResult]):
    """Interactive modal for choosing or saving the active reasoning effort level."""

    _prefix: ClassVar[str] = "thinking"
    _hint: ClassVar[str] = "Enter select · Ctrl+S save default · Esc close"
    BINDINGS: ClassVar[list[BindingType]] = [Binding("ctrl+s", "activate('save')", priority=True)]

    def __init__(self, levels: _StrSeq, current_level: str, *, model: str) -> None:
        super().__init__()
        self._levels, self._current = list(levels), current_level
        self._title_text = f"Thinking Level — {model_display_name(model)}"

    def _refresh(self, query: str, *, initial: bool = False) -> None:
        _ = (query, initial)
        rows = [(lv, f"{'●' if lv == self._current else ' '} {lv}") for lv in self._levels]
        self._populate(rows, self._current)

    def action_activate(self, mode: str = "once") -> None:
        idx = self.query_one("#thinking-list", OptionList).highlighted
        if idx is not None and 0 <= idx < len(self._levels):
            self.dismiss(ThinkingSelectionResult(self._levels[idx], mode == "save"))
