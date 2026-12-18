"""Opt-in Logfire and OpenTelemetry instrumentation setup."""

import os

import logfire

from py_agent.config import PySettings


def configure_telemetry(settings: PySettings) -> bool:
    """Enable Logfire instrumentation when opted in via configuration."""
    if not settings.telemetry_enabled:
        os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
        return False
    logfire.configure(service_name=settings.logfire_service_name)
    logfire.instrument_pydantic_ai()
    return True
