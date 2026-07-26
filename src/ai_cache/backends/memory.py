"""In-process backend backed by an ordered dict.

Fastest possible lookups and no filesystem footprint, at the cost of losing
everything when the process exits. Useful on its own for tests and short-lived
jobs, and as the hot tier of :class:`~ai_cache.backends.tiered.TieredBackend`.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Iterator, Optional, Tuple

from .._types import CacheEntry
from .base import CacheBackend, _sort_key_for_policy

__all__ = ["MemoryBackend"]


class MemoryBackend(CacheBackend):
    """Thread-safe, bounded, in-memory entry store."""

    name = "memory"

    def __init__(self, max_entries: Optional[int] = None) -> None:
        self._data: "OrderedDict[Tuple[str, str], CacheEntry]" = OrderedDict()
        self._lock = threading.RLock()
        self._max_entries = max_entries

    @staticmethod
    def _id(key: str, namespace: str) -> Tuple[str, str]:
        return (namespace, key)

    def get(self, key: str, namespace: str = "default") -> Optional[CacheEntry]:
        with self._lock:
            entry = self._data.get(self._id(key, namespace))
            if entry is not None:
                # Move-to-end keeps insertion order == recency order, which makes
                # LRU eviction an O(1) pop from the front.
                self._data.move_to_end(self._id(key, namespace))
            return entry

    def set(self, entry: CacheEntry) -> None:
        with self._lock:
            self._data[self._id(entry.key, entry.namespace)] = entry
            self._data.move_to_end(self._id(entry.key, entry.namespace))
            if self._max_entries is not None:
                while len(self._data) > self._max_entries:
                    self._data.popitem(last=False)

    def delete(self, key: str, namespace: str = "default") -> bool:
        with self._lock:
            return self._data.pop(self._id(key, namespace), None) is not None

    def clear(self, namespace: Optional[str] = None) -> int:
        with self._lock:
            if namespace is None:
                removed = len(self._data)
                self._data.clear()
                return removed
            doomed = [k for k in self._data if k[0] == namespace]
            for k in doomed:
                del self._data[k]
            return len(doomed)

    def touch(self, key: str, namespace: str = "default") -> None:
        with self._lock:
            entry = self._data.get(self._id(key, namespace))
            if entry is not None:
                entry.accessed_at = time.time()
                entry.hits += 1
                self._data.move_to_end(self._id(key, namespace))

    def count(self, namespace: Optional[str] = None) -> int:
        with self._lock:
            if namespace is None:
                return len(self._data)
            return sum(1 for k in self._data if k[0] == namespace)

    def total_size(self, namespace: Optional[str] = None) -> int:
        with self._lock:
            return sum(
                e.size_bytes
                for k, e in self._data.items()
                if namespace is None or k[0] == namespace
            )

    def iter_entries(
        self,
        namespace: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CacheEntry]:
        with self._lock:
            snapshot = list(self._data.values())
        snapshot.sort(key=lambda e: e.created_at, reverse=True)
        yielded = 0
        for entry in snapshot:
            if namespace is not None and entry.namespace != namespace:
                continue
            if provider is not None and entry.provider != provider:
                continue
            if model is not None and entry.model != model:
                continue
            yield entry
            yielded += 1
            if limit is not None and yielded >= limit:
                return

    def invalidate(
        self,
        namespace: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        tag: Optional[str] = None,
        older_than: Optional[float] = None,
    ) -> int:
        with self._lock:
            doomed = []
            for identity, entry in self._data.items():
                if namespace is not None and entry.namespace != namespace:
                    continue
                if provider is not None and entry.provider != provider:
                    continue
                if model is not None and entry.model != model:
                    continue
                if tag is not None and tag not in entry.tags:
                    continue
                if older_than is not None and entry.created_at >= older_than:
                    continue
                doomed.append(identity)
            for identity in doomed:
                del self._data[identity]
            return len(doomed)

    def purge_expired(self, now: Optional[float] = None) -> int:
        moment = now if now is not None else time.time()
        with self._lock:
            doomed = [k for k, e in self._data.items() if e.is_expired(moment)]
            for k in doomed:
                del self._data[k]
            return len(doomed)

    def enforce_limits(
        self, max_entries: Optional[int], max_size_bytes: Optional[int], policy: str
    ) -> int:
        if policy == "none":
            return 0
        with self._lock:
            evicted = 0
            if max_entries is not None and len(self._data) > max_entries:
                order = sorted(
                    self._data.items(), key=lambda kv: _sort_key_for_policy(policy)(kv[1])
                )
                for identity, _ in order[: len(self._data) - max_entries]:
                    del self._data[identity]
                    evicted += 1

            if max_size_bytes is not None:
                total = sum(e.size_bytes for e in self._data.values())
                if total > max_size_bytes:
                    order = sorted(
                        self._data.items(), key=lambda kv: _sort_key_for_policy(policy)(kv[1])
                    )
                    for identity, entry in order:
                        if total <= max_size_bytes:
                            break
                        total -= entry.size_bytes
                        del self._data[identity]
                        evicted += 1
            return evicted

    def close(self) -> None:
        with self._lock:
            self._data.clear()
