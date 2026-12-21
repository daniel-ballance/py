"""Git unified diff path unquoting and fallback header path extraction."""

_C_ESCAPES: dict[str, bytes] = {
    '"': b'"',
    "\\": b"\\",
    "a": b"\a",
    "b": b"\b",
    "f": b"\f",
    "n": b"\n",
    "r": b"\r",
    "t": b"\t",
    "v": b"\v",
}
_OCTAL_DIGITS = frozenset("01234567")
_MIN_QUOTED_LEN = 2


def decode_c_quoted(body: str) -> str:
    """Decode Git C-escaped and octal UTF-8 byte sequences."""
    buf = bytearray()
    idx = 0
    length = len(body)
    while idx < length:
        ch = body[idx]
        if ch != "\\" or idx + 1 >= length:
            buf.extend(ch.encode("utf-8"))
            idx += 1
            continue
        nxt = body[idx + 1]
        if nxt in _C_ESCAPES:
            buf.extend(_C_ESCAPES[nxt])
            idx += 2
        elif idx + 3 < length and all(c in _OCTAL_DIGITS for c in body[idx + 1 : idx + 4]):
            buf.append(int(body[idx + 1 : idx + 4], 8) & 0xFF)
            idx += 4
        else:
            buf.extend(nxt.encode("utf-8"))
            idx += 2
    return buf.decode("utf-8", errors="replace")


def unquote_path(raw: str) -> str:
    """Unquote a Git C-quoted path token if enclosed in double quotes."""
    if len(raw) >= _MIN_QUOTED_LEN and raw[0] == '"' and raw[-1] == '"':
        return decode_c_quoted(raw[1:-1])
    return raw


def parse_header_path(line: str, prefix: str, strip_prefix: str) -> str | None:
    """Extract a path from a `--- ` or `+++ ` header line, returning None for /dev/null."""
    raw_path = line[len(prefix) :].split("\t", 1)[0]
    if raw_path == "/dev/null":
        return None
    path = unquote_path(raw_path)
    if strip_prefix and path.startswith(strip_prefix):
        return path[len(strip_prefix) :]
    return path


def _scan_quoted_pair(payload: str) -> tuple[str, str] | None:
    idx = 1
    while idx < len(payload):
        if payload[idx] == "\\":
            idx += 2
        elif payload[idx] == '"':
            rest = payload[idx + 1 :]
            return (payload[: idx + 1], rest[1:]) if rest.startswith(" ") else None
        else:
            idx += 1
    return None


def _split_git_paths(payload: str) -> tuple[str, str] | None:
    if payload.startswith('"'):
        return _scan_quoted_pair(payload)
    if payload.endswith('"') and ' "' in payload:
        split_at = payload.find(' "b/')
        if split_at < 0:
            split_at = payload.find(' "')
        return payload[:split_at], payload[split_at + 1 :]
    mid = (len(payload) - 1) // 2
    if (
        len(payload) % 2 == 1
        and payload[mid] == " "
        and payload.startswith("a/")
        and payload[mid + 1 :].startswith("b/")
        and payload[2:mid] == payload[mid + 3 :]
    ):
        return payload[:mid], payload[mid + 1 :]
    if payload.startswith("a/") and payload.count(" b/") == 1:
        left, right = payload.split(" b/", 1)
        return left, f"b/{right}"
    return None


def parse_git_diff_paths(payload: str) -> tuple[str | None, str | None]:
    """Parse fallback old/new paths from a `diff --git` header payload."""
    pair = _split_git_paths(payload)
    if pair is None:
        return None, None
    left, right = unquote_path(pair[0]), unquote_path(pair[1])
    return (
        left.removeprefix("a/"),
        right.removeprefix("b/"),
    )
