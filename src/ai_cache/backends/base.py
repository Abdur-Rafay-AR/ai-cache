"""Storage backend interface.

Backends store :class:`~ai_cache._types.CacheEntry` objects and nothing else.
They are deliberately ignorant of providers, pricing, and interception; that
separation is what lets the same eviction and statistics logic run against an
in-memory dict, a SQLite file, or a Redis cluster.

Implementations must be safe to call from multiple threads.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterator, Optional

from .._types import CacheEntry

__all__ = ["CacheBackend"]


class CacheBackend(ABC):
    """Abstract key/value store for cache entries."""

    name: str = "base"

    # ------------------------------------------------------------------ core

    @abstractmethod
    def get(self, key: str, namespace: str = "default") -> Optional[CacheEntry]:
        """Return the entry for ``key``, or ``None``.

        Implementations must *not* apply TTL themselves beyond reporting
        ``expires_at``; expiry policy belongs to the engine so that
        ``serve_stale_on_error`` remains possible.
        """

    @abstractmethod
    def set(self, entry: CacheEntry) -> None:
        """Insert or replace ``entry``."""

    @abstractmethod
    def delete(self, key: str, namespace: str = "default") -> bool:
        """Remove one entry. Returns whether it existed."""

    @abstractmethod
    def clear(self, namespace: Optional[str] = None) -> int:
        """Remove every entry (optionally within one namespace). Returns count."""

    @abstractmethod
    def touch(self, key: str, namespace: str = "default") -> None:
        """Record an access, for recency/frequency-based eviction."""

    # ------------------------------------------------------------- inspection

    @abstractmethod
    def count(self, namespace: Optional[str] = None) -> int:
        """Number of stored entries."""

    @abstractmethod
    def total_size(self, namespace: Optional[str] = None) -> int:
        """Approximate stored payload size in bytes."""

    @abstractmethod
    def iter_entries(
        self,
        namespace: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CacheEntry]:
        """Yield entries matching the filters, newest first."""

    # ------------------------------------------------------------ maintenance

    @abstractmethod
    def invalidate(
        self,
        namespace: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        tag: Optional[str] = None,
        older_than: Optional[float] = None,
    ) -> int:
        """Bulk-delete by predicate. Returns the number removed.

        Filters combine with AND. Passing no filter removes everything, which
        callers should treat as deliberate.
        """

    @abstractmethod
    def purge_expired(self, now: Optional[float] = None) -> int:
        """Delete entries past their ``expires_at``. Returns the number removed."""

    @abstractmethod
    def enforce_limits(
        self, max_entries: Optional[int], max_size_bytes: Optional[int], policy: str
    ) -> int:
        """Evict until the store fits the limits. Returns the number evicted."""

    def close(self) -> None:  # noqa: B027 - optional hook, not every backend holds resources
        """Release resources. Safe to call more than once."""

    # ---------------------------------------------------------------- semantic

    def iter_embeddings(
        self, namespace: str, provider: str, model: str, limit: int
    ) -> Iterator[CacheEntry]:
        """Candidate entries for semantic search, most recently used first.

        Restricted to the same provider *and* model: a stored answer from one
        model is not a valid substitute for another, however similar the
        prompts are.

        This generic implementation filters in Python so every backend supports
        semantic matching. Backends that can push the filter down to storage
        (SQLite does) should override it -- otherwise a large cache pays to
        deserialize entries it will immediately discard.
        """
        candidates = [
            entry
            for entry in self.iter_entries(namespace=namespace, provider=provider, model=model)
            if entry.embedding is not None
        ]
        candidates.sort(key=lambda e: e.accessed_at, reverse=True)
        return iter(candidates[:limit])

    # ------------------------------------------------------------- convenience

    def stats(self) -> Dict[str, Any]:
        """Backend-level counters, merged into ``ai_cache.get_stats()``."""
        return {"backend": self.name, "entries": self.count(), "size_bytes": self.total_size()}

    def __enter__(self) -> "CacheBackend":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"<{type(self).__name__} entries={self.count()}>"


def _sort_key_for_policy(policy: str):
    """Return a sort key that orders entries worst-to-keep first.

    Shared by every backend so ``lru``/``lfu``/``fifo`` mean the same thing
    regardless of where entries live.
    """
    if policy == "lru":
        return lambda e: e.accessed_at
    if policy == "lfu":
        return lambda e: (e.hits, e.accessed_at)
    if policy == "fifo":
        return lambda e: e.created_at
    raise ValueError(f"Unsupported eviction policy: {policy}")
