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
    "NullBackend",
    "RedisBackend",
    "SQLiteBackend",
    "TieredBackend",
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
        return _build_redis(config)
    if kind == "tiered":
        cold: CacheBackend = (
            _build_redis(config) if config.redis_url else SQLiteBackend(config.db_path)
        )
        return TieredBackend.with_memory(cold, max_entries=config.memory_entries)

    raise ConfigurationError(f"Unknown backend: {kind!r}")


def _build_redis(config: "CacheConfig") -> CacheBackend:
    """Build a Redis backend, deferring the optional import to call time.

    The URL is re-checked here rather than trusted from the caller: this is
    reachable both from ``backend="redis"`` and as the cold tier of
    ``backend="tiered"``, and a missing URL should raise a configuration error
    naming the problem instead of a TypeError from inside the redis client.
    """
    from .redis import RedisBackend

    if not config.redis_url:
        raise ConfigurationError("A Redis backend requires redis_url")
    return RedisBackend(config.redis_url, prefix=f"ai-cache:{config.namespace}")
