"""Opt-in Logfire and OpenTelemetry instrumentation setup."""

lazy import logfire

from py_agent.config import PySettings, suppress_pydantic_ai_banner


def configure_telemetry(settings: PySettings) -> bool:
    """Enable silent, non-crashing Logfire instrumentation when opted in via configuration."""
    if not settings.telemetry_enabled:
        suppress_pydantic_ai_banner()
        return False
    logfire.configure(
        service_name=settings.logfire_service_name,
        console=False,
        send_to_logfire="if-token-present",
    )
    logfire.instrument_pydantic_ai()
    return True
