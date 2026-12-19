"""Interactive Textual modals for model selection, scoped model cycling, and thinking effort."""

from collections.abc import Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import ClassVar

from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from py_agent.config.providers import canonical_model_spec
from py_agent.interfaces.tui.chrome import format_token_count
from py_agent.protocol import ModelCatalogEntry

_SEPS = frozenset("/:-_. ")
type _Catalog = Sequence[ModelCatalogEntry]
type _StrSeq = Sequence[str]


@dataclass(frozen=True, slots=True)
class ModelSelectionResult:
    spec: str
    save_default: bool = False
    reasoning_levels: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ThinkingSelectionResult:
    """Selection outcome returned by ThinkingPickerModal."""

    level: str
    save_default: bool = False


def fuzzy_match_score(query: str, text: str) -> int:
    """Score a fuzzy match of query against text (0 for no match, higher for stronger match)."""
    q, t = query.strip().lower(), text.strip().lower()
    if not q or not t:
        return 1 if not q and t else 0
    if q == t:
        return 1000
    if t.startswith(q):
        return max(500, 800 - (len(t) - len(q)))
    if (idx := t.find(q)) >= 0:
        return max(200, 400 - idx)
    pos = streak = bonus = 0
    for ch in q:
        if (found := t.find(ch, pos)) < 0:
            return 0
        streak = streak + 1 if found == pos else 0
        hit = not found or t[found - 1] in _SEPS
        bonus += 10 + streak * 2 if found == pos else (8 if hit else 0)
        pos = found + 1
    return min(199, max(1, 40 + bonus - (len(t) - len(q))))


def resolve_model_query(
    query: str, models: _Catalog
) -> tuple[ModelCatalogEntry | None, list[ModelCatalogEntry]]:
    """Resolve a model query to an exact/unique match and ranked candidate list."""
    if not (low := canonical_model_spec(query.strip().lower())):
        return None, list(models)
    if exact := next((m for m in models if m.spec.lower() == low), None):
        return exact, [exact]
    if hits := [m for m in models if m.model_id.lower() == low]:
        return (hits[0] if len(hits) == 1 else None), hits
    toks = low.split()
    scored = []
    for i, m in enumerate(models):
        pts = [max(fuzzy_match_score(t, f) for f in (m.spec, m.model_id, m.provider)) for t in toks]
        if all(pts):
            scored.append((-sum(pts), i, m))
    ranked = [m for _s, _i, m in sorted(scored)]
    return (ranked[0] if len(ranked) == 1 else None), ranked


def _resolve_scoped(models: _Catalog, patterns: _StrSeq) -> list[ModelCatalogEntry]:
    if not patterns:
        return list(models)
    ordered, seen = [], set[str]()
    for pat in map(canonical_model_spec, map(str.strip, patterns)):
        for m in models:
            if m.spec not in seen and (m.spec == pat or fnmatchcase(m.spec, pat)):
                seen.add(m.spec)
                ordered.append(m)
    return ordered


def cycle_scoped_model(
    current: str, models: _Catalog, scoped_patterns: _StrSeq, *, delta: int = 1
) -> ModelCatalogEntry | None:
    """Return the next or previous model in the resolved scoped cycle, wrapping around."""
    if not (ordered := _resolve_scoped(models, scoped_patterns)):
        return None
    low = canonical_model_spec(current.lower())
    idx = next((i for i, m in enumerate(ordered) if m.spec.lower() == low), None)
    pos = (idx + delta) % len(ordered) if idx is not None else (0 if delta >= 0 else -1)
    return ordered[pos]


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
            yield Static(self._hint, classes="modal-hint", markup=False)

    def on_mount(self) -> None:
        self._refresh(self._initial_query, initial=True)
        self.query_one(f"#{self._prefix}-{'search' if self._placeholder else 'list'}").focus()

    def _populate(self, rows: Sequence[tuple[str, str]], highlight_id: str | None = None) -> None:
        opt_list = self.query_one(f"#{self._prefix}-list", OptionList)
        opt_list.clear_options()
        hi = 0
        for idx, (opt_id, text) in enumerate(rows):
            opt_list.add_option(Option(Content(text), id=opt_id))
            if highlight_id is not None and opt_id == highlight_id:
                hi = idx
        if rows:
            opt_list.highlighted = hi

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
    _hint: ClassVar[str] = "Enter select · Ctrl+S save default · Tab scoped/all · Esc close"
    BINDINGS: ClassVar[list[BindingType]] = [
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
    ) -> None:
        super().__init__()
        self._models = list(models)
        self._current = canonical_model_spec(current_model)
        self._scoped = tuple(scoped_models)
        scoped = _resolve_scoped(self._models, self._scoped) if self._scoped else []
        self._scoped_specs = {m.spec for m in scoped}
        self._scoped_only, self._initial_query = False, initial_query
        self._title_text = "Select Model (All)" if self._scoped else "Select Model"
        self._visible: list[ModelCatalogEntry] = []

    def _refresh(self, query: str, *, initial: bool = False) -> None:
        scoped = self._scoped_only and bool(self._scoped)
        pool = _resolve_scoped(self._models, self._scoped) if scoped else self._models
        self._visible = resolve_model_query(query, pool)[1]
        rows: list[tuple[str, str]] = []
        specs = self._scoped_specs
        for m in self._visible:
            mark = "●" if m.spec == self._current else ("★" if m.spec in specs else " ")
            cw = m.context_window
            tail = f" {format_token_count(cw)}" if cw is not None and cw > 0 else ""
            if m.reasoning_levels:
                tail += " think"
            rows.append((m.spec, f"{mark} {m.model_id} [{m.provider}]{tail}"))
        self._populate(rows, self._current if initial else None)

    def action_activate(self, mode: str = "once") -> None:
        idx = self.query_one("#model-list", OptionList).highlighted
        if idx is not None and 0 <= idx < len(self._visible):
            m = self._visible[idx]
            self.dismiss(ModelSelectionResult(m.spec, mode == "save", tuple(m.reasoning_levels)))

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
        init = _resolve_scoped(self._models, scoped_models) if scoped_models else []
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
        self._title_text = f"Thinking Level — {model}"

    def _refresh(self, query: str, *, initial: bool = False) -> None:
        _ = (query, initial)
        rows = [(lv, f"{'●' if lv == self._current else ' '} {lv}") for lv in self._levels]
        self._populate(rows, self._current)

    def action_activate(self, mode: str = "once") -> None:
        idx = self.query_one("#thinking-list", OptionList).highlighted
        if idx is not None and 0 <= idx < len(self._levels):
            self.dismiss(ThinkingSelectionResult(self._levels[idx], mode == "save"))
