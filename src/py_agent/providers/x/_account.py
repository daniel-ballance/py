"""Lightweight account-naming helpers for The X Subscription (`x`)."""

PROVIDER_NAME = "x"


def account_name(profile: str | None = None) -> str:
    """Return credential storage key (`x` or `x@<profile>`)."""
    return f"{PROVIDER_NAME}@{profile}" if profile is not None and len(profile) > 0 else "x"
