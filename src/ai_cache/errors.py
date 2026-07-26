"""Exception hierarchy for ai-cache.

Every error raised by this library derives from :class:`AICacheError`, so
applications can guard an entire integration with a single ``except`` clause::

    try:
        ai_cache.enable(backend="redis", redis_url=...)
    except AICacheError as exc:
        log.warning("caching unavailable: %s", exc)
"""

from __future__ import annotations

__all__ = [
    "AICacheError",
    "BackendError",
    "BackendUnavailableError",
    "ConfigurationError",
    "InterceptorError",
    "NotEnabledError",
    "SerializationError",
]


class AICacheError(Exception):
    """Base class for all ai-cache errors."""


class ConfigurationError(AICacheError, ValueError):
    """Raised when a configuration value is missing, malformed, or contradictory."""


class BackendError(AICacheError, RuntimeError):
    """Raised when a storage backend fails to complete an operation."""


class BackendUnavailableError(BackendError):
    """Raised when a backend cannot be constructed (missing driver, bad URL, ...)."""


class SerializationError(AICacheError, TypeError):
    """Raised when a request or response cannot be converted to a cacheable form."""


class NotEnabledError(AICacheError, RuntimeError):
    """Raised when an API requiring an active cache is called before ``enable()``."""

    def __init__(
        self, message: str = "Cache is not enabled. Call ai_cache.enable() first."
    ) -> None:
        super().__init__(message)


class InterceptorError(AICacheError, RuntimeError):
    """Raised when a provider interceptor cannot patch or unpatch its SDK."""
