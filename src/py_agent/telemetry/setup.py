"""Opt-in Logfire and OpenTelemetry instrumentation setup."""

lazy import logfire

from py_agent.config import PySettings, suppress_pydantic_ai_banner

INSTALL_HINT = (
    "Telemetry is on but Logfire is not installed. "
    "Install Py's telemetry extra or run `uv run --extra telemetry py --telemetry`."
)


class TelemetryUnavailableError(RuntimeError):
    """Telemetry was asked for in an installation without the `telemetry` extra."""


def configure_telemetry(settings: PySettings) -> bool:
    """Enable silent Logfire instrumentation when opted in; without Logfire, say how to get it.

    Logfire is an extra because an installed Logfire is imported by every Pydantic model
    build, whether telemetry is on or not. Asking for telemetry without it is an error, so
    traces are never silently missing.
    """
    if not settings.telemetry_enabled:
        suppress_pydantic_ai_banner()
        return False
    try:
        logfire.configure(
            service_name=settings.logfire_service_name,
            console=False,
            send_to_logfire="if-token-present",
        )
    except ModuleNotFoundError as exc:
        if exc.name != "logfire":
            raise
        raise TelemetryUnavailableError(INSTALL_HINT) from exc
    logfire.instrument_pydantic_ai()
    return True
