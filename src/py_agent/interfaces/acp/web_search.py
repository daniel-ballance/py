"""ACP title and result metadata projection for built-in web_search and web_fetch."""

import json
from collections.abc import Mapping, Sequence

from acp.experimental.v2 import schema as acp
from pydantic import JsonValue

from py_agent.interfaces.acp.nested import content_text
from py_agent.plugins.tool_io import bounded, clip

MAX_TITLE_ARG = 160
WEB_TOOLS = frozenset({"web_search", "web_fetch"})
_MAX_SNIPPET = 300
_STATUS_KEYS = frozenset({"status", "type", "error", "error_code", "sources", "results"})
_FAILED_STATUSES = frozenset({"failed", "incomplete"})


def _single_line(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [line for item in value if (line := _single_line(item))]


def _parse_json(raw: str) -> tuple[bool, JsonValue]:
    stripped = raw.strip()
    if not stripped or (stripped != "null" and not stripped.startswith(("{", "["))):
        return False, None
    try:
        return True, json.loads(stripped)
    except ValueError, RecursionError:
        return False, None


def _web_action(args: object) -> Mapping[str, object]:
    if not isinstance(args, Mapping):
        return {}
    nested = args.get("action")
    if isinstance(nested, Mapping):
        return {**nested, **{k: v for k, v in args.items() if k != "action"}}
    return args


def _web_call_meta(args: object) -> dict[str, JsonValue]:
    action = _web_action(args)
    meta: dict[str, JsonValue] = {}
    if action_type := _single_line(action.get("type")):
        meta["action"] = action_type
    query = _single_line(action.get("query"))
    queries = _string_list(action.get("queries"))
    if query:
        meta["query"] = query
    elif len(queries) == 1:
        meta["query"] = queries[0]
    if queries and queries != ([query] if query else []):
        meta["queries"] = list(queries)
    if pattern := _single_line(action.get("pattern")):
        meta["pattern"] = pattern
    if url := _single_line(action.get("url")):
        meta["url"] = url
    if urls := _string_list(action.get("urls")):
        meta["urls"] = list(urls)
    return meta


def _str_field(meta: Mapping[str, JsonValue], key: str) -> str:
    value = meta.get(key)
    return value if isinstance(value, str) else ""


def _str_list_field(meta: Mapping[str, JsonValue], key: str) -> list[str]:
    value = meta.get(key)
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _web_label(name: str, meta: Mapping[str, JsonValue]) -> str:
    query = _str_field(meta, "query")
    queries = _str_list_field(meta, "queries")
    pattern = _str_field(meta, "pattern")
    url = _str_field(meta, "url")
    urls = _str_list_field(meta, "urls")
    if name == "web_fetch":
        return url or ", ".join(urls) or query
    if query:
        return query
    if queries:
        return ", ".join(queries)
    if pattern and url:
        return f"{pattern} · {url}"
    return pattern or url or ", ".join(urls)


def web_title(name: str, args: object) -> str:
    """Return a concise single-line ACP title for web_search or web_fetch."""
    label = _web_label(name, _web_call_meta(args))
    return f"{name} {label[:MAX_TITLE_ARG]}" if label else name


def _normalize_item(item: object) -> dict[str, str] | None:
    if not isinstance(item, Mapping):
        return None
    entry: dict[str, str] = {}
    if title := _single_line(item.get("title")):
        entry["title"] = title
    for key in ("url", "uri", "href", "source_website_url", "image_url"):
        if url := _single_line(item.get(key)):
            entry["url"] = url
            break
    for key in ("snippet", "body", "caption"):
        if snippet := _single_line(item.get(key)):
            entry["snippet"] = (
                snippet if len(snippet) <= _MAX_SNIPPET else f"{snippet[: _MAX_SNIPPET - 1]}…"
            )
            break
    if age := _single_line(item.get("page_age")):
        entry["pageAge"] = age
    return entry or None


def _normalize_items(raw_items: object) -> list[dict[str, str]]:
    if not isinstance(raw_items, list):
        return []
    return [entry for item in raw_items if (entry := _normalize_item(item)) is not None]


def _format_items(items: Sequence[Mapping[str, str]]) -> str:
    lines: list[str] = []
    for item in items:
        title, url, snippet = item.get("title", ""), item.get("url", ""), item.get("snippet", "")
        line = f"- {title} ({url})" if title and url else f"- {url or title}"
        if snippet:
            line = f"{line}\n  {snippet}"
        lines.append(line)
    return clip("\n".join(lines))


def _summary(
    meta: Mapping[str, JsonValue],
    *,
    failed: bool,
    provider_status: str = "",
    error_code: str = "",
    empty_results: bool = False,
) -> str:
    action = _str_field(meta, "action")
    url = _str_field(meta, "url")
    pattern = _str_field(meta, "pattern")
    target = _web_label("web_search", meta)
    if error_code:
        base = f"Web search failed ({error_code})"
        return f"{base}: {target}" if target else base
    if action == "open_page" and url:
        return f"Web page open {provider_status or 'failed'}: {url}" if failed else f"Opened {url}"
    if action == "find_in_page" and pattern:
        scope = f'"{pattern}" in {url}' if url else f'"{pattern}"'
        return (
            f"Page search {provider_status or 'failed'} for {scope}"
            if failed
            else f"Searched page for {scope}"
        )
    if failed:
        label = (
            f"Web search {provider_status}"
            if provider_status in _FAILED_STATUSES
            else "Web search failed"
        )
    else:
        label = "Web search completed (0 results)" if empty_results else "Web search completed"
    return f"{label}: {target}" if target else label


def _update(
    call_id: str, *, failed: bool, raw_output: dict[str, JsonValue], text: str
) -> acp.SessionToolCallUpdate:
    return acp.SessionToolCallUpdate(
        tool_call_id=call_id,
        status="failed" if failed else "completed",
        raw_output=bounded(raw_output),
        content=[acp.ContentToolCallContent(content=acp.TextContentBlock(text=clip(text)))],
    )


def _json_items(items: Sequence[Mapping[str, str]]) -> list[JsonValue]:
    return [dict[str, JsonValue](item) for item in items]


def _error_text(parsed: Mapping[str, JsonValue]) -> str:
    if code := _single_line(parsed.get("error_code")):
        return code
    err = parsed.get("error")
    if text := _single_line(err):
        return text
    if isinstance(err, Mapping):
        return (
            _single_line(err.get("message"))
            or _single_line(err.get("code"))
            or json.dumps(err, ensure_ascii=False)
        )
    return ""


def _dict_result(
    call_id: str, meta: dict[str, JsonValue], parsed: Mapping[str, JsonValue], *, failed: bool
) -> acp.SessionToolCallUpdate:
    provider_status = _single_line(parsed.get("status")).lower()
    error_code = _error_text(parsed)
    is_failed = (
        failed
        or provider_status in _FAILED_STATUSES
        or parsed.get("type") == "web_search_tool_result_error"
        or bool(error_code)
    )
    effective_status = (
        (provider_status if provider_status in _FAILED_STATUSES else "failed")
        if is_failed
        else (provider_status or "completed")
    )
    results = _normalize_items(parsed.get("results"))
    sources = _normalize_items(parsed.get("sources"))
    extra: dict[str, JsonValue] = {k: v for k, v in parsed.items() if k not in _STATUS_KEYS}
    out: dict[str, JsonValue] = {"status": effective_status, **meta}
    if error_code:
        summary = _summary(meta, failed=True, error_code=error_code)
        out.update({"error": error_code, "summary": summary})
        return _update(call_id, failed=True, raw_output=out, text=summary)
    if results:
        out["results"] = _json_items(results)
        if sources:
            out["sources"] = _json_items(sources)
        return _update(call_id, failed=is_failed, raw_output=out, text=_format_items(results))
    if sources:
        out["sources"] = _json_items(sources)
        return _update(call_id, failed=is_failed, raw_output=out, text=_format_items(sources))
    if extra:
        out["data"] = extra
        return _update(
            call_id,
            failed=is_failed,
            raw_output=out,
            text=json.dumps(extra, ensure_ascii=False, indent=2),
        )
    raw_results = parsed.get("results")
    empty_results = isinstance(raw_results, list) and len(raw_results) == 0
    if empty_results:
        out["results"] = []
    summary = _summary(
        meta, failed=is_failed, provider_status=effective_status, empty_results=empty_results
    )
    out["summary"] = summary
    return _update(call_id, failed=is_failed, raw_output=out, text=summary)


def _list_result(
    call_id: str, meta: dict[str, JsonValue], parsed: list[JsonValue], *, failed: bool
) -> acp.SessionToolCallUpdate:
    out: dict[str, JsonValue] = {"status": "failed" if failed else "completed", **meta}
    if not parsed:
        summary = _summary(meta, failed=failed, empty_results=True)
        out.update({"results": [], "summary": summary})
        return _update(call_id, failed=failed, raw_output=out, text=summary)
    items = _normalize_items(parsed)
    if items:
        has_result_fields = any(
            isinstance(raw, Mapping)
            and (
                raw.get("type") == "web_search_result"
                or any(k in raw for k in ("snippet", "body", "caption", "page_age"))
            )
            for raw in parsed
        )
        out["results" if has_result_fields else "sources"] = _json_items(items)
        return _update(call_id, failed=failed, raw_output=out, text=_format_items(items))
    if all(isinstance(item, str) and item.strip() for item in parsed):
        lines: list[JsonValue] = [str(item).strip() for item in parsed]
        out["results"] = lines
        return _update(
            call_id, failed=failed, raw_output=out, text="\n".join(str(line) for line in lines)
        )
    out["results"] = parsed
    return _update(
        call_id,
        failed=failed,
        raw_output=out,
        text=json.dumps(parsed, ensure_ascii=False, indent=2),
    )


def web_search_result(
    call_id: str,
    args: object,
    content: object,
    error: str | None = None,
    *,
    failed: bool = False,
) -> acp.SessionToolCallUpdate:
    """Project built-in web_search results with query metadata and non-blank summaries."""
    meta = _web_call_meta(args)
    is_failed = failed or error is not None
    raw = error or content_text(content)
    is_json, parsed = _parse_json(raw)
    if is_json and isinstance(parsed, Mapping):
        return _dict_result(call_id, meta, parsed, failed=is_failed)
    if is_json and isinstance(parsed, list):
        return _list_result(call_id, meta, parsed, failed=is_failed)
    cleaned = "" if is_json and parsed is None else raw.strip()
    if cleaned:
        key = "error" if is_failed else "text"
        out: dict[str, JsonValue] = {"status": "failed" if is_failed else "completed", **meta}
        out[key] = clip(cleaned)
        return _update(call_id, failed=is_failed, raw_output=out, text=cleaned)
    summary = _summary(meta, failed=is_failed)
    out = {"status": "failed" if is_failed else "completed", **meta, "summary": summary}
    return _update(call_id, failed=is_failed, raw_output=out, text=summary)
