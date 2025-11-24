"""
Telemetry provider implementations.

This module defines the abstract base class for telemetry providers and
implements concrete providers for different observability platforms.
"""
from abc import ABC, abstractmethod
from typing import Any, Optional
import os


class TelemetryProvider(ABC):
    """Abstract base class for telemetry providers."""

    @abstractmethod
    def configure(self, **kwargs: Any) -> None:
        """
        Configure the telemetry provider.

        Args:
            **kwargs: Provider-specific configuration options
        """
        pass

    @abstractmethod
    def instrument_pydantic_ai(self) -> None:
        """Instrument Pydantic AI for tracing."""
        pass

    @abstractmethod
    def log_info(self, message: str, **kwargs: Any) -> None:
        """
        Log an informational message.

        Args:
            message: The message to log
            **kwargs: Additional context to include
        """
        pass

    @abstractmethod
    def log_error(self, message: str, error: Optional[Exception] = None, **kwargs: Any) -> None:
        """
        Log an error message.

        Args:
            message: The error message
            error: Optional exception object
            **kwargs: Additional context to include
        """
        pass

    @abstractmethod
    def trace_span(self, name: str, **kwargs: Any) -> Any:
        """
        Create a tracing span context manager.

        Args:
            name: Name of the span
            **kwargs: Additional span attributes

        Returns:
            Context manager for the span
        """
        pass


class DisabledTelemetryProvider(TelemetryProvider):
    """
    No-op telemetry provider that does nothing.

    Use this when you want to disable telemetry entirely.
    """

    def configure(self, **kwargs: Any) -> None:
        """No-op configuration."""
        pass

    def instrument_pydantic_ai(self) -> None:
        """No-op instrumentation."""
        pass

    def log_info(self, message: str, **kwargs: Any) -> None:
        """No-op info logging."""
        pass

    def log_error(self, message: str, error: Optional[Exception] = None, **kwargs: Any) -> None:
        """No-op error logging."""
        pass

    def trace_span(self, name: str, **kwargs: Any) -> Any:
        """Return a no-op context manager."""
        from contextlib import nullcontext
        return nullcontext()


class LogfireTelemetryProvider(TelemetryProvider):
    """
    Logfire telemetry provider.

    Provides observability using Pydantic's Logfire platform.
    Requires the 'logfire' package to be installed.
    """

    def __init__(self):
        self._logfire = None
        self._configured = False

    def configure(self, **kwargs: Any) -> None:
        """
        Configure Logfire.

        Args:
            token: Optional Logfire token (defaults to LOGFIRE_TOKEN env var)
            project_name: Optional project name
            **kwargs: Additional Logfire configuration options
        """
        try:
            import logfire
            self._logfire = logfire

            # Only configure if not already done
            if not self._configured:
                # Get token from kwargs or environment
                token = kwargs.get('token') or os.getenv('LOGFIRE_TOKEN')

                if token:
                    # Configure with provided options
                    config_kwargs = {}
                    if 'project_name' in kwargs:
                        config_kwargs['project_name'] = kwargs['project_name']

                    self._logfire.configure(**config_kwargs)
                else:
                    # Configure with defaults (will use environment variables)
                    self._logfire.configure()

                self._configured = True

        except ImportError:
            raise ImportError(
                "Logfire provider requires 'logfire' package. "
                "Install it with: pip install logfire"
            )

    def instrument_pydantic_ai(self) -> None:
        """Instrument Pydantic AI for tracing."""
        if self._logfire and self._configured:
            try:
                self._logfire.instrument_pydantic_ai()
            except Exception:
                # Silently fail if instrumentation doesn't work
                pass

    def log_info(self, message: str, **kwargs: Any) -> None:
        """Log an informational message."""
        if self._logfire and self._configured:
            self._logfire.info(message, **kwargs)

    def log_error(self, message: str, error: Optional[Exception] = None, **kwargs: Any) -> None:
        """Log an error message."""
        if self._logfire and self._configured:
            if error:
                kwargs['error'] = str(error)
                kwargs['error_type'] = type(error).__name__
            self._logfire.error(message, **kwargs)

    def trace_span(self, name: str, **kwargs: Any) -> Any:
        """Create a Logfire span."""
        if self._logfire and self._configured:
            return self._logfire.span(name, **kwargs)
        else:
            from contextlib import nullcontext
            return nullcontext()


class ConsoleTelemetryProvider(TelemetryProvider):
    """
    Simple console-based telemetry provider.

    Logs telemetry data to stdout. Useful for development and debugging.
    """

    def __init__(self):
        self._enabled = True

    def configure(self, **kwargs: Any) -> None:
        """Configure console telemetry."""
        self._enabled = kwargs.get('enabled', True)

    def instrument_pydantic_ai(self) -> None:
        """Console provider doesn't support Pydantic AI instrumentation."""
        if self._enabled:
            print("[Telemetry] Pydantic AI instrumentation not available for console provider")

    def log_info(self, message: str, **kwargs: Any) -> None:
        """Log info to console."""
        if self._enabled:
            context = " | ".join(f"{k}={v}" for k, v in kwargs.items())
            if context:
                print(f"[INFO] {message} | {context}")
            else:
                print(f"[INFO] {message}")

    def log_error(self, message: str, error: Optional[Exception] = None, **kwargs: Any) -> None:
        """Log error to console."""
        if self._enabled:
            context = " | ".join(f"{k}={v}" for k, v in kwargs.items())
            error_msg = f" | error={error}" if error else ""
            if context:
                print(f"[ERROR] {message} | {context}{error_msg}")
            else:
                print(f"[ERROR] {message}{error_msg}")

    def trace_span(self, name: str, **kwargs: Any) -> Any:
        """Create a simple console span context manager."""
        from contextlib import contextmanager

        @contextmanager
        def console_span():
            if self._enabled:
                context = " | ".join(f"{k}={v}" for k, v in kwargs.items())
                print(f"[SPAN START] {name}" + (f" | {context}" if context else ""))
            try:
                yield
            finally:
                if self._enabled:
                    print(f"[SPAN END] {name}")

        return console_span()


class OpenTelemetryProvider(TelemetryProvider):
    """
    OpenTelemetry telemetry provider.

    Provides observability using OpenTelemetry standard.
    Requires the 'opentelemetry-api' and related packages to be installed.

    Note: This is a basic implementation. For production use, you may want
    to configure exporters, processors, and other OpenTelemetry components.
    """

    def __init__(self):
        self._tracer = None
        self._configured = False

    def configure(self, **kwargs: Any) -> None:
        """
        Configure OpenTelemetry.

        Args:
            service_name: Name of the service (default: 'agent-foundry')
            **kwargs: Additional OpenTelemetry configuration options
        """
        try:
            from opentelemetry import trace
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.resources import Resource

            if not self._configured:
                service_name = kwargs.get('service_name', 'agent-foundry')

                # Create resource with service name
                resource = Resource.create({"service.name": service_name})

                # Set up tracer provider
                provider = TracerProvider(resource=resource)
                trace.set_tracer_provider(provider)

                # Get tracer
                self._tracer = trace.get_tracer(__name__)
                self._configured = True

        except ImportError:
            raise ImportError(
                "OpenTelemetry provider requires 'opentelemetry-api' and 'opentelemetry-sdk'. "
                "Install them with: pip install opentelemetry-api opentelemetry-sdk"
            )

    def instrument_pydantic_ai(self) -> None:
        """OpenTelemetry doesn't have built-in Pydantic AI instrumentation."""
        pass

    def log_info(self, message: str, **kwargs: Any) -> None:
        """Log info (OpenTelemetry uses events/logs)."""
        # OpenTelemetry logging would require additional setup
        # For simplicity, we'll skip this in the basic implementation
        pass

    def log_error(self, message: str, error: Optional[Exception] = None, **kwargs: Any) -> None:
        """Log error (OpenTelemetry uses events/logs)."""
        pass

    def trace_span(self, name: str, **kwargs: Any) -> Any:
        """Create an OpenTelemetry span."""
        if self._tracer and self._configured:
            return self._tracer.start_as_current_span(name, attributes=kwargs)
        else:
            from contextlib import nullcontext
            return nullcontext()
