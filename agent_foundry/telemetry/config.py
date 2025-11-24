"""
Telemetry configuration management.

This module handles the configuration and retrieval of telemetry providers.
"""
from typing import Optional, Any
import os

from agent_foundry.telemetry.providers import (
    TelemetryProvider,
    DisabledTelemetryProvider,
    LogfireTelemetryProvider,
    ConsoleTelemetryProvider,
    OpenTelemetryProvider,
)


# Global telemetry provider instance
_telemetry_provider: Optional[TelemetryProvider] = None


# Provider registry
TELEMETRY_PROVIDERS = {
    "disabled": DisabledTelemetryProvider,
    "none": DisabledTelemetryProvider,
    "logfire": LogfireTelemetryProvider,
    "console": ConsoleTelemetryProvider,
    "opentelemetry": OpenTelemetryProvider,
    "otel": OpenTelemetryProvider,  # Alias
}


def configure_telemetry(
    provider: str = "disabled",
    auto_configure: bool = True,
    **kwargs: Any
) -> TelemetryProvider:
    """
    Configure the telemetry provider.

    Args:
        provider: Name of the telemetry provider to use.
                 Options: 'disabled', 'logfire', 'console', 'opentelemetry'
                 Default: 'disabled'
        auto_configure: Whether to automatically configure the provider
                       using environment variables and defaults (default: True)
        **kwargs: Provider-specific configuration options

    Returns:
        The configured telemetry provider instance

    Examples:
        >>> # Disable telemetry
        >>> configure_telemetry(provider="disabled")

        >>> # Use Logfire
        >>> configure_telemetry(provider="logfire", token="your-token")

        >>> # Use console for debugging
        >>> configure_telemetry(provider="console")

        >>> # Use OpenTelemetry
        >>> configure_telemetry(provider="opentelemetry", service_name="my-agent")

    Environment Variables:
        AGENT_TELEMETRY_PROVIDER: Default telemetry provider to use
        LOGFIRE_TOKEN: Logfire authentication token (for Logfire provider)
    """
    global _telemetry_provider

    # Allow environment variable to override default
    if provider == "disabled" and os.getenv("AGENT_TELEMETRY_PROVIDER"):
        provider = os.getenv("AGENT_TELEMETRY_PROVIDER", "disabled")

    # Get provider class
    provider_lower = provider.lower()
    if provider_lower not in TELEMETRY_PROVIDERS:
        available = ", ".join(TELEMETRY_PROVIDERS.keys())
        raise ValueError(
            f"Unknown telemetry provider: {provider}. "
            f"Available providers: {available}"
        )

    # Create provider instance
    provider_class = TELEMETRY_PROVIDERS[provider_lower]
    _telemetry_provider = provider_class()

    # Configure if requested
    if auto_configure:
        try:
            _telemetry_provider.configure(**kwargs)
        except Exception as e:
            # If configuration fails, fall back to disabled provider
            print(f"Warning: Failed to configure {provider} telemetry: {e}")
            print("Falling back to disabled telemetry")
            _telemetry_provider = DisabledTelemetryProvider()
            _telemetry_provider.configure()

    return _telemetry_provider


def get_telemetry() -> TelemetryProvider:
    """
    Get the current telemetry provider instance.

    If no provider has been configured, returns a disabled provider.

    Returns:
        The current telemetry provider

    Example:
        >>> telemetry = get_telemetry()
        >>> telemetry.log_info("Agent started")
        >>> with telemetry.trace_span("agent_execution"):
        ...     # Your code here
        ...     pass
    """
    global _telemetry_provider

    if _telemetry_provider is None:
        # Auto-configure from environment or use disabled by default
        provider_name = os.getenv("AGENT_TELEMETRY_PROVIDER", "disabled")
        configure_telemetry(provider=provider_name)

    return _telemetry_provider


def reset_telemetry() -> None:
    """
    Reset the telemetry provider to None.

    This is primarily useful for testing or when you want to
    reconfigure telemetry from scratch.
    """
    global _telemetry_provider
    _telemetry_provider = None
