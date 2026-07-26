"""ai-cache: transparent, cost-aware caching for LLM API responses.

Enable it once and every call your process makes to OpenAI, Anthropic, or
Google Gemini is fingerprinted and cached. Repeats are served locally in
microseconds instead of being re-billed and re-waited-on::

    import ai_cache
    ai_cache.enable(ttl="24h")

    # unchanged application code from here on
    from openai import OpenAI
    client = OpenAI()
    client.chat.completions.create(model="gpt-4o", messages=[...])

Then find out what it bought you::

    stats = ai_cache.get_stats()
    print(f"{stats['hit_rate']:.0%} hit rate, ${stats['cost_saved_usd']:.2f} saved")

See https://github.com/Abdur-Rafay-AR/ai-cache for the full documentation.
"""

from __future__ import annotations

from ._types import CacheEntry, CacheStatus, LookupResult, Usage
from .config import CacheConfig
from .core import (
    active_providers,
    bypass,
    clear,
    configure,
    disable,
    enable,
    entries,
    get_engine,
    get_stats,
    invalidate,
    is_enabled,
    maintain,
    on_event,
    refresh,
    scope,
)
from .decorators import cached
from .engine import CacheEngine
from .errors import (
    AICacheError,
    BackendError,
    BackendUnavailableError,
    ConfigurationError,
    NotEnabledError,
    SerializationError,
)
from .observability import CacheEvent, configure_logging

__version__ = "0.2.0"

__all__ = [
    "__version__",
    # Lifecycle
    "enable",
    "disable",
    "is_enabled",
    "configure",
    # Scopes
    "bypass",
    "refresh",
    "scope",
    "cached",
    # Management
    "clear",
    "invalidate",
    "maintain",
    "entries",
    # Introspection
    "get_stats",
    "get_engine",
    "on_event",
    "active_providers",
    "configure_logging",
    # Types
    "CacheConfig",
    "CacheEngine",
    "CacheEntry",
    "CacheEvent",
    "CacheStatus",
    "LookupResult",
    "Usage",
    # Errors
    "AICacheError",
    "BackendError",
    "BackendUnavailableError",
    "ConfigurationError",
    "NotEnabledError",
    "SerializationError",
]


def __getattr__(name: str):
    """Expose optional submodules lazily.

    ``ai_cache.pricing`` and ``ai_cache.semantic`` are useful but not needed on
    the import path of a program that just calls ``enable()``.
    """
    if name in ("pricing", "semantic", "backends", "keys", "serialization"):
        import importlib

        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
