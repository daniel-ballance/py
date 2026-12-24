"""Read clipboard bytes before attempting text decoding; keep image data out of drafts."""

import asyncio
import base64
import shutil
from contextlib import suppress
from dataclasses import dataclass, field

from ag_ui.core import DataSource

PASTE_COLLAPSE_MIN_LINES = 3
PASTE_COLLAPSE_MIN_CHARS = 500
CLIPBOARD_TIMEOUT_SECONDS = 1.0
_ClipboardCmds = tuple[tuple[str, tuple[str, ...]], ...]
_CLIPBOARD_READ: _ClipboardCmds = (
    ("wl-paste", ("--no-newline",)),
    ("xclip", ("-o", "-selection", "clipboard")),
    *(
        ("xclip", ("-o", "-selection", "clipboard", "-target", f"image/{kind}"))
        for kind in ("png", "jpeg", "webp", "gif")
    ),
    ("xsel", ("--clipboard", "--output")),
    ("pbpaste", ()),
)
_CLIPBOARD_WRITE: _ClipboardCmds = (
    ("wl-copy", ("--type", "text/plain")),
    ("xclip", ("-i", "-selection", "clipboard")),
    ("xsel", ("--clipboard", "--input")),
    ("pbcopy", ()),
)


def format_paste_marker(paste_id: int, text: str) -> str | None:
    """Return a Pi-style compact paste marker for large pastes, or None for short text."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if (line_count := normalized.count("\n") + 1) > PASTE_COLLAPSE_MIN_LINES:
        return f"[paste #{paste_id} +{line_count} lines]"
    if len(normalized) > PASTE_COLLAPSE_MIN_CHARS:
        return f"[paste #{paste_id} {len(normalized)} chars]"
    return None


async def _output(proc: asyncio.subprocess.Process, payload: bytes | None) -> bytes | None:
    try:
        out, _ = await asyncio.wait_for(proc.communicate(payload), CLIPBOARD_TIMEOUT_SECONDS)
        return out
    finally:
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()


async def _run_clipboard(commands: _ClipboardCmds, payload: bytes | None) -> bytes | None:
    stdin = asyncio.subprocess.PIPE if payload is not None else None
    stdout = asyncio.subprocess.DEVNULL if payload is not None else asyncio.subprocess.PIPE
    for binary, args in commands:
        if (exe := shutil.which(binary)) is None:
            continue
        try:
            proc = await asyncio.create_subprocess_exec(
                exe, *args, stdin=stdin, stdout=stdout, stderr=asyncio.subprocess.DEVNULL
            )
            out = await _output(proc, payload)
        except OSError, TimeoutError:
            continue
        if proc.returncode == 0:
            return out if out is not None else b""
    return None


async def write_system_clipboard(text: str) -> bool:
    """Write text to the local OS clipboard using wl-copy, xclip, xsel, or pbcopy."""
    return await _run_clipboard(_CLIPBOARD_WRITE, text.encode("utf-8")) is not None


_SIGNATURES = {
    b"\x89PNG\r\n\x1a\n": "png",
    b"\xff\xd8\xff": "jpeg",
    b"GIF87a": "gif",
    b"GIF89a": "gif",
}
_MAX_IMAGE = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class PastedImage:
    marker: str
    source: DataSource = field(repr=False)


def selected_images(text: str, images: tuple[PastedImage, ...]) -> tuple[PastedImage, ...]:
    """Only submit markers still present, in the order they appear in the draft."""
    return tuple(
        sorted((i for i in images if i.marker in text), key=lambda i: text.index(i.marker))
    )


def image_kind(raw: bytes) -> str | None:
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return "webp"
    return next((kind for sig, kind in _SIGNATURES.items() if raw.startswith(sig)), None)


def clipboard_content(raw: bytes, number: int) -> str | PastedImage:
    """Reject unknown binary data instead of making lossy text, even on double paste."""
    if raw.startswith(b"data:image/") and b";base64," in raw[:64]:
        raw = base64.b64decode(raw.partition(b",")[2], validate=True)
        if image_kind(raw) is None:
            raise ValueError
    if (kind := image_kind(raw)) is not None:
        if len(raw) > _MAX_IMAGE:
            raise ValueError
        source = DataSource(value=base64.b64encode(raw).decode("ascii"), mime_type=f"image/{kind}")
        return PastedImage(f"[image #{number} {kind.upper()}]", source)
    if b"\x00" in raw or b"\x1b" in raw:
        raise ValueError
    return raw.decode("utf-8")


async def read_system_clipboard() -> bytes | None:
    return await _run_clipboard(_CLIPBOARD_READ, None)
