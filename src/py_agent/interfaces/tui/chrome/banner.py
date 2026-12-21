"""Pi-style startup banner: the Py pixel emblem beside width-aware session hints."""

import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict, Unpack

from textual.content import Content, Span
from textual.events import Resize
from textual.widgets import Static

from py_agent.config.keybindings import DEFAULTS, EDITOR, INTERRUPT, Keybindings
from py_agent.interfaces.tui.keys.hotkeys import label as key_label

PY_BANNER_VERSION = "v0.1.0"
LOGO_WIDTH = 5
LOGO_GAP = 2
STACK_BELOW_WIDTH = 32
DEFAULT_BANNER_WIDTH = 100
COMPACT_WIDTH = 68
_MUTED, _KEY, _TITLE = "#565f89", "#7aa2f7", "bold #c0caf5"
_SEP = " · "
BANNER_HINTS: tuple[tuple[str, str], ...] = (
    ("esc", "interrupt"),
    ("ctrl+c twice", "quit"),
    ("/", "commands"),
    ("f1", "palette"),
    ("!", "shell"),
    ("shift+tab", "thinking level"),
    ("ctrl+l", "model"),
    ("ctrl+p", "cycle models"),
    ("ctrl+o", "tool output"),
    ("ctrl+t", "thinking blocks"),
    ("ctrl+g", "editor"),
)

_LOGO_COLORS: dict[str, str] = {"L": "#5A9FD4", "D": "#306998", "Y": "#FFD43B"}
_LOGO_GRID: tuple[str, ...] = ("LLL..", "D.Y.Y", "DDYYY", "D...Y", "D.YYY", ".....")


def shorten_workspace_path(raw_path: str) -> str:
    """Collapse the user's home directory prefix to `~` when applicable."""
    home = str(Path.home())
    if raw_path == home:
        return "~"
    prefix = f"{home}/"
    if raw_path.startswith(prefix):
        return f"~/{raw_path[len(prefix) :]}"
    return raw_path


def _pixel(top: str, bottom: str) -> Content:
    match _LOGO_COLORS.get(top), _LOGO_COLORS.get(bottom):
        case None, None:
            return Content(" ")
        case str() as top_c, None:
            return Content("▀", [Span(0, 1, top_c)])
        case None, str() as bot_c:
            return Content("▄", [Span(0, 1, bot_c)])
        case str() as top_c, str() as bot_c if top_c == bot_c:
            return Content("█", [Span(0, 1, top_c)])
        case str() as top_c, str() as bot_c:
            return Content("▀", [Span(0, 1, f"{top_c} on {bot_c}")])


def render_logo_rows() -> list[Content]:
    """Render the 5x6 pixel grid as three half-block terminal rows."""
    return [
        Content.assemble(*(_pixel(t, b) for t, b in zip(top, bot, strict=True)))
        for top, bot in zip(_LOGO_GRID[::2], _LOGO_GRID[1::2], strict=True)
    ]


def _hint(key: str, label: str) -> Content:
    return Content.assemble(Content(key, [Span(0, len(key), _KEY)]), Content(f" {label}"))


def pack_hints(width: int, *, compact: bool = False, keys: Keybindings = DEFAULTS) -> list[Content]:
    """Greedily pack hints into rows no wider than `width`, never splitting one hint."""
    rows: list[Content] = []
    current: Content | None = None
    for default, label in BANNER_HINTS[:5] if compact else BANNER_HINTS:
        key = default
        action = {
            "esc": INTERRUPT,
            "ctrl+g": EDITOR,
            "ctrl+c twice": "app.clear",
            "ctrl+l": "app.model.select",
            "shift+tab": "app.thinking.cycle",
            "ctrl+p": "app.model.cycleForward",
            "ctrl+o": "app.tools.expand",
            "ctrl+t": "app.thinking.toggle",
        }.get(key)
        if action is not None:
            if not keys[action]:
                continue
            key = key_label(keys, action, first=True).lower()
            if action == "app.clear":
                key += " twice"
        item = _hint(key, label)
        if current is None:
            current = item
        elif len(current) + len(_SEP) + len(item) <= width:
            current = Content.assemble(
                current, Content(_SEP, [Span(0, len(_SEP), "#414868")]), item
            )
        else:
            rows.append(current)
            current = item
    if current is not None:
        rows.append(current)
    return [row.stylize_before(_MUTED) for row in rows]


_MIN_PATH_ROOM = len("…/x")


def _title_row(workspace: str, width: int) -> Content:
    title = Content.assemble(
        Content("py", [Span(0, 2, _TITLE)]),
        Content(f" {PY_BANNER_VERSION}", [Span(0, len(PY_BANNER_VERSION) + 1, _MUTED)]),
    )
    room = width - len(title) - len(_SEP)
    if len(workspace) == 0 or room < _MIN_PATH_ROOM:
        return title
    shown = workspace if len(workspace) <= room else f"…{workspace[-(room - 1) :]}"
    return Content.assemble(title, Content(f"{_SEP}{shown}", [Span(0, len(shown) + 3, _MUTED)]))


def _resource_lines(
    files: Sequence[str],
    skills: Sequence[str],
    plugins: Sequence[str],
    width: int,
    *,
    compact: bool,
) -> list[Content]:
    lines: list[Content] = []
    sections: list[tuple[str, Sequence[str]]] = [
        ("Context", [name for name in ("AGENTS.md", "CLAUDE.md", "README.md") if name in files]),
        ("Skills", skills),
        ("Plugins", plugins),
    ]
    for title, items in sections:
        if len(items) == 0:
            continue
        header = f"[{title}]"
        if compact:
            row = Content.assemble((f"{header:<10}", "#e0af68"), (", ".join(items), "#a9b1d6"))
            lines.append(row.truncate(width, ellipsis=True))
            continue
        body = textwrap.fill(
            ", ".join(items),
            width=max(width, 12),
            initial_indent="  ",
            subsequent_indent="  ",
            break_long_words=False,
            break_on_hyphens=False,
        )
        lines.extend(
            [
                Content(""),
                Content(header, [Span(0, len(header), "#e0af68")]),
                Content(body, [Span(0, len(body), "#a9b1d6")]),
            ]
        )
    return lines


class _BannerOptions(TypedDict, total=False):
    files: Sequence[str]
    width: int | None
    keys: Keybindings


def build_welcome_content(
    *,
    workspace: str,
    skills: Sequence[str],
    plugins: Sequence[str],
    **options: Unpack[_BannerOptions],
) -> Content:
    """Lay text beside the emblem, indenting overflow rows so the emblem never wraps apart."""
    width = options.get("width")
    keys = options.get("keys", DEFAULTS)
    files = options.get("files", ())
    total = width if width is not None and width > 0 else DEFAULT_BANNER_WIDTH
    compact = (
        STACK_BELOW_WIDTH <= total <= COMPACT_WIDTH and sum(map(bool, (files, skills, plugins))) > 1
    )
    logo = render_logo_rows()
    indent = LOGO_WIDTH + LOGO_GAP
    if total < STACK_BELOW_WIDTH:
        text_rows = [
            _title_row(shorten_workspace_path(workspace), total),
            *pack_hints(total, keys=keys),
        ]
        lines = [*logo, *text_rows]
    else:
        room = total - indent
        text_rows = [
            _title_row(shorten_workspace_path(workspace), room),
            *pack_hints(room, compact=compact, keys=keys),
        ]
        blank = Content(" " * LOGO_WIDTH)
        lines = []
        for idx in range(max(len(logo), len(text_rows))):
            left = logo[idx] if idx < len(logo) else blank
            right = text_rows[idx] if idx < len(text_rows) else Content("")
            lines.append(Content.assemble(left, Content(" " * LOGO_GAP), right))
    if compact:
        lines.append(Content(""))
    lines.extend(_resource_lines(files, skills, plugins, total, compact=compact))
    return Content("\n").join(lines)


class WelcomeBanner(Static):
    """Scrollable Pi-style startup summary mounted at the top of the transcript."""

    can_focus = False

    def __init__(
        self, workspace: str, *, width: int | None = None, keys: Keybindings = DEFAULTS
    ) -> None:
        super().__init__(
            build_welcome_content(
                workspace=workspace, skills=(), plugins=(), width=width, keys=keys
            ),
            id="welcome-banner",
            classes="welcome-banner",
            markup=False,
        )
        self.keybindings = keys
        self._workspace = workspace
        self._skills: tuple[str, ...] = ()
        self._plugins: tuple[str, ...] = ()
        self._files: tuple[str, ...] = ()

    def refresh_banner(
        self,
        *,
        workspace: str,
        skills: Sequence[str],
        plugins: Sequence[str],
        files: Sequence[str] = (),
    ) -> None:
        """Update the startup block with resolved runtime workspace, skills, and plugins."""
        self._workspace, self._skills = workspace, tuple(skills)
        self._plugins, self._files = tuple(plugins), tuple(files)
        self.refresh_keys()

    def on_resize(self, event: Resize) -> None:
        _ = event
        self.refresh_keys()

    def refresh_keys(self) -> None:
        width = self.content_region.width if self.is_mounted else 0
        self.update(
            build_welcome_content(
                workspace=self._workspace,
                skills=self._skills,
                plugins=self._plugins,
                files=self._files,
                width=width or None,
                keys=self.keybindings,
            )
        )
