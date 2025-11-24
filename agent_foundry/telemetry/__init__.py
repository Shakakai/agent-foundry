"""
Telemetry system for AgentFoundry.

Provides a configurable telemetry abstraction that allows switching between
different observability providers (Logfire, OpenTelemetry, custom, etc.) or
disabling telemetry entirely.

Usage:
    from agent_foundry.telemetry import configure_telemetry, get_telemetry

    # Configure telemetry provider
    configure_telemetry(provider="logfire", token="your-token")

    # Or disable telemetry
    configure_telemetry(provider="disabled")

    # Use telemetry
    telemetry = get_telemetry()
    telemetry.instrument_pydantic_ai()
"""

from agent_foundry.telemetry.config import configure_telemetry, get_telemetry, reset_telemetry
from agent_foundry.telemetry.providers import TelemetryProvider

__all__ = [
    "configure_telemetry",
    "get_telemetry",
    "reset_telemetry",
    "TelemetryProvider",
]
