"""Pluggable storage backends and the factory that builds them from config."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..errors import ConfigurationError
from .base import CacheBackend
from .memory import MemoryBackend
from .sqlite import SQLiteBackend
from .tiered import TieredBackend

if TYPE_CHECKING:  # pragma: no cover
    from ..config import CacheConfig

__all__ = [
    "CacheBackend",
    "MemoryBackend",
    "SQLiteBackend",
    "TieredBackend",
    "RedisBackend",
    "NullBackend",
    "build_backend",
]


def __getattr__(name: str):
    """Import the Redis backend lazily so ``redis`` stays optional."""
    if name == "RedisBackend":
        from .redis import RedisBackend

        return RedisBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class NullBackend(CacheBackend):
    """Stores nothing and always misses.

    Useful for A/B measuring the cache's effect and for disabling caching in a
    specific environment without stripping ``enable()`` calls from the code.
    """

    name = "null"

    def get(self, key, namespace="default"):
        return None

    def set(self, entry):
        return None

    def delete(self, key, namespace="default"):
        return False

    def clear(self, namespace=None):
        return 0

    def touch(self, key, namespace="default"):
        return None

    def count(self, namespace=None):
        return 0

    def total_size(self, namespace=None):
        return 0

    def iter_entries(self, namespace=None, provider=None, model=None, limit=None):
        return iter(())

    def invalidate(self, namespace=None, provider=None, model=None, tag=None, older_than=None):
        return 0

    def purge_expired(self, now=None):
        return 0

    def enforce_limits(self, max_entries, max_size_bytes, policy):
        return 0


def build_backend(config: "CacheConfig") -> CacheBackend:
    """Instantiate the backend described by ``config``."""
    kind = config.backend

    if kind == "memory":
        return MemoryBackend(max_entries=config.max_entries)
    if kind == "null":
        return NullBackend()
    if kind == "sqlite":
        return SQLiteBackend(config.db_path)
    if kind == "redis":
        from .redis import RedisBackend

        if not config.redis_url:
            raise ConfigurationError("backend='redis' requires redis_url")
        return RedisBackend(config.redis_url, prefix=f"ai-cache:{config.namespace}")
    if kind == "tiered":
        cold = (
            RedisBackendFactory(config)
            if config.redis_url
            else SQLiteBackend(config.db_path)
        )
        return TieredBackend.with_memory(cold, max_entries=config.memory_entries)

    raise ConfigurationError(f"Unknown backend: {kind!r}")


def RedisBackendFactory(config: "CacheConfig") -> CacheBackend:  # noqa: N802
    """Build a Redis cold tier, deferring the optional import to call time."""
    from .redis import RedisBackend

    return RedisBackend(config.redis_url, prefix=f"ai-cache:{config.namespace}")
