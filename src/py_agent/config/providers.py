"""Shared provider spelling for configuration, display and scoped model matching."""


def provider_label(prefix: str) -> str:
    """Distinguish the ChatGPT subscription from OpenAI API usage."""
    return "chatgpt" if prefix == "openai-codex" else prefix


def canonical_provider(prefix: str) -> str:
    return "openai-codex" if prefix == "chatgpt" else prefix


def canonical_model_spec(spec: str) -> str:
    prefix, sep, name = spec.partition(":")
    if sep and prefix.lower() == "chatgpt":
        return f"{canonical_provider(prefix.lower())}:{name}"
    return spec
