"""Readable model names for ACP pickers. Option values keep the exact model specs."""

import re

from py_agent.config.providers import canonical_provider

PROVIDER_NAMES = {
    "openai-codex": "ChatGPT",
    "claude": "Claude",
    "google-ai": "Google AI",
    "x": "X",
    "openai": "OpenAI API",
    "anthropic": "Anthropic API",
    "google": "Gemini API",
    "xai": "xAI API",
}
_WORDS = {"gpt": "GPT", "oss": "OSS"}
_VERSION = re.compile(r"\d+(?:\.\d+)*")
_DATE = re.compile(r"\d{4}|\d{8}")
_MINOR = re.compile(r"\d{1,2}")
_SIZE = re.compile(r"\d+[a-z]")


def _word(token: str) -> str:
    if token in _WORDS:
        return _WORDS[token]
    return token.upper() if _SIZE.fullmatch(token) else token[:1].upper() + token[1:]


def model_title(model_id: str) -> str:
    """Turn `claude-opus-5-5` into `Claude Opus 5.5` and `gpt-6.3-astra` into `GPT-6.3 Astra`."""
    words: list[str] = []
    for token in model_id.lower().split("-"):
        if not token or (words and _DATE.fullmatch(token)):
            continue
        if _MINOR.fullmatch(token) and words and _VERSION.fullmatch(words[-1]):
            words[-1] = f"{words[-1]}.{token}"
        elif words and words[-1] == "Non":
            words[-1] = f"Non-{_word(token)}"
        else:
            words.append(_word(token))
    if len(words) > 1 and words[0] == "GPT":
        words[:2] = [f"GPT-{words[1]}"]
    return " ".join(words) or model_id


def model_name(spec: str, *, scoped: bool) -> str:
    """Name a model, adding its provider unless the agent serves only one provider."""
    head, sep, model = spec.partition(":")
    if not sep:
        return spec
    provider, _, profile = head.partition("@")
    title = model_title(model)
    if profile.strip():
        title = f"{title} ({profile.strip()})"
    if scoped:
        return title
    label = PROVIDER_NAMES.get(canonical_provider(provider.strip().lower()), provider)
    return f"{label} · {title}"
