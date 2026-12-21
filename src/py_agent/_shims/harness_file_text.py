"""SHIM(pydantic-ai-harness): Read banners, content hashes and misses out of FileSystem results.

`read_file` starts its result with `[<path> | <n> lines | hash:<hex>]`, edits end theirs with
` [hash:<hex>]` for the model's later `expected_hash`, and a missing path is the text
`Path not found: <path>`. The harness gives none of these in structured form and has no option to
leave them out of what a person sees, so interfaces find them by their text.

Remove when: review-by: 2027-06-01
"""

import re

_READ_BANNER = re.compile(r"^\[(?P<path>[^|\]]+) \| (?P<size>\d+ lines?) \| hash:[0-9a-f]+\]$")
_HASH_SUFFIX = re.compile(r"\s*\[hash:[0-9a-f]+\]")
_LEADING_BANNER = re.compile(r"^\[[^\n]* \| hash:[^]]+\]\n")


def read_banner_path(line: str) -> str | None:
    """Return the path a stripped `read_file` banner line names, or None for any other line."""
    match = _READ_BANNER.match(line)
    return match["path"] if match is not None else None


def drop_content_hash(line: str) -> str:
    """Remove the ` [hash:<hex>]` suffix an edit result line ends with."""
    return _HASH_SUFFIX.sub("", line)


def drop_leading_banner(text: str) -> str:
    """Remove the banner line a `read_file` result starts with."""
    return _LEADING_BANNER.sub("", text)


def is_missing_path(path: object, result: object) -> bool:
    """Report whether a `read_file` or `file_info` result says `path` does not exist."""
    return result == f"Path not found: {path}"
