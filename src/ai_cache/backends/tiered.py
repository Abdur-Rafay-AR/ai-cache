"""Two-tier backend: a small in-process cache in front of a durable store.

Rationale: a SQLite lookup costs roughly 50-200 microseconds, which is
negligible against a network call but not against a tight evaluation loop that
replays the same handful of prompts thousands of times. Fronting the durable
store with an :class:`~ai_cache.backends.memory.MemoryBackend` turns those
repeats into dictionary lookups while keeping persistence.

Writes go to both tiers. Reads check hot first and promote cold hits, so the
working set migrates upward on its own.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, Optional

from .._types import CacheEntry
from .base import CacheBackend
from .memory import MemoryBackend

__all__ = ["TieredBackend"]


class TieredBackend(CacheBackend):
    """Composes a fast volatile tier with a durable one."""

    name = "tiered"

    def __init__(self, hot: CacheBackend, cold: CacheBackend) -> None:
        self.hot = hot
        self.cold = cold

    @classmethod
    def with_memory(cls, cold: CacheBackend, max_entries: int = 512) -> "TieredBackend":
        return cls(MemoryBackend(max_entries=max_entries), cold)

    def get(self, key: str, namespace: str = "default") -> Optional[CacheEntry]:
        entry = self.hot.get(key, namespace)
        if entry is not None:
            return entry
        entry = self.cold.get(key, namespace)
        if entry is not None:
            self.hot.set(entry)
        return entry

    def set(self, entry: CacheEntry) -> None:
        self.cold.set(entry)
        self.hot.set(entry)

    def delete(self, key: str, namespace: str = "default") -> bool:
        hot_removed = self.hot.delete(key, namespace)
        cold_removed = self.cold.delete(key, namespace)
        return hot_removed or cold_removed

    def clear(self, namespace: Optional[str] = None) -> int:
        self.hot.clear(namespace)
        # The cold tier is authoritative for counts; the hot tier holds a subset.
        return self.cold.clear(namespace)

    def touch(self, key: str, namespace: str = "default") -> None:
        self.hot.touch(key, namespace)
        self.cold.touch(key, namespace)

    def count(self, namespace: Optional[str] = None) -> int:
        return self.cold.count(namespace)

    def total_size(self, namespace: Optional[str] = None) -> int:
        return self.cold.total_size(namespace)

    def iter_entries(
        self,
        namespace: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CacheEntry]:
        return self.cold.iter_entries(namespace, provider, model, limit)

    def invalidate(
        self,
        namespace: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        tag: Optional[str] = None,
        older_than: Optional[float] = None,
    ) -> int:
        # The hot tier cannot be filtered precisely without duplicating the
        # predicate, and it is small and reconstructible -- so drop it wholesale.
        self.hot.clear(namespace)
        return self.cold.invalidate(namespace, provider, model, tag, older_than)

    def purge_expired(self, now: Optional[float] = None) -> int:
        self.hot.purge_expired(now)
        return self.cold.purge_expired(now)

    def enforce_limits(
        self, max_entries: Optional[int], max_size_bytes: Optional[int], policy: str
    ) -> int:
        evicted = self.cold.enforce_limits(max_entries, max_size_bytes, policy)
        if evicted:
            # Entries evicted from cold may still sit in hot, where they would
            # be served past their eviction. Clearing hot keeps the tiers honest.
            self.hot.clear()
        return evicted

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": self.name,
            "entries": self.cold.count(),
            "size_bytes": self.cold.total_size(),
            "hot": self.hot.stats(),
            "cold": self.cold.stats(),
        }

    def close(self) -> None:
        self.hot.close()
        self.cold.close()

    def __getattr__(self, item: str) -> Any:
        """Delegate backend-specific extras (``iter_embeddings``, ``vacuum``)
        to the durable tier, so semantic search and maintenance still work."""
        return getattr(self.cold, item)
