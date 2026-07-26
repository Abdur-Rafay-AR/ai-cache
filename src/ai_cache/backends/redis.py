"""Redis backend for caches shared across processes or machines.

The Python ``redis`` package is an optional dependency (``pip install
ai-cache[redis]``); importing this module without it raises a clear
:class:`~ai_cache.errors.BackendUnavailableError` rather than an ImportError
traceback from deep inside the library.

Entries are stored as JSON strings under ``{prefix}:{namespace}:{key}``. Redis
handles TTL natively via ``EXPIRE``, so expired entries vanish without the
library sweeping for them. Secondary indexes are maintained as sets so that
``invalidate(provider=...)`` does not need a ``SCAN`` over the whole keyspace.
"""

from __future__ import annotations

import contextlib
import json
import time
from typing import Any, Iterator, List, Optional

from .._types import CacheEntry
from ..errors import BackendError, BackendUnavailableError
from .base import CacheBackend

__all__ = ["RedisBackend"]


class RedisBackend(CacheBackend):
    """Networked cache store backed by Redis."""

    name = "redis"

    def __init__(
        self,
        url: str,
        *,
        prefix: str = "ai-cache",
        socket_timeout: float = 5.0,
        client: Any = None,
    ) -> None:
        if client is None:
            try:
                import redis  # type: ignore[import-not-found]
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise BackendUnavailableError(
                    "The redis backend requires the 'redis' package. "
                    "Install it with: pip install ai-cache[redis]"
                ) from exc
            try:
                client = redis.Redis.from_url(
                    url, decode_responses=True, socket_timeout=socket_timeout
                )
                client.ping()
            except Exception as exc:  # pragma: no cover - network dependent
                raise BackendUnavailableError(f"Cannot reach Redis at {url}: {exc}") from exc
        self._redis = client
        self._prefix = prefix

    # ------------------------------------------------------------------ keys

    def _entry_key(self, key: str, namespace: str) -> str:
        return f"{self._prefix}:e:{namespace}:{key}"

    def _index_key(self, kind: str, value: str) -> str:
        return f"{self._prefix}:i:{kind}:{value}"

    def _namespace_index(self, namespace: str) -> str:
        return f"{self._prefix}:ns:{namespace}"

    # ------------------------------------------------------------------ core

    def get(self, key: str, namespace: str = "default") -> Optional[CacheEntry]:
        raw = self._redis.get(self._entry_key(key, namespace))
        if raw is None:
            return None
        try:
            return CacheEntry.from_dict(json.loads(raw))
        except (ValueError, KeyError) as exc:
            # A corrupt or forward-incompatible value must not take down the
            # caller; drop it and report a miss.
            self._redis.delete(self._entry_key(key, namespace))
            raise BackendError(f"Corrupt cache entry {key}: {exc}") from exc

    def set(self, entry: CacheEntry) -> None:
        payload = json.dumps(entry.to_dict(), ensure_ascii=False, default=str)
        entry.size_bytes = entry.size_bytes or len(payload.encode("utf-8"))
        redis_key = self._entry_key(entry.key, entry.namespace)

        pipe = self._redis.pipeline()
        pipe.set(redis_key, payload)
        if entry.expires_at is not None:
            ttl = max(1, int(entry.expires_at - time.time()))
            pipe.expire(redis_key, ttl)
        pipe.sadd(self._namespace_index(entry.namespace), entry.key)
        pipe.sadd(self._index_key("provider", entry.provider), redis_key)
        pipe.sadd(self._index_key("model", entry.model), redis_key)
        for tag in entry.tags:
            pipe.sadd(self._index_key("tag", tag), redis_key)
        pipe.execute()

    def delete(self, key: str, namespace: str = "default") -> bool:
        redis_key = self._entry_key(key, namespace)
        pipe = self._redis.pipeline()
        pipe.delete(redis_key)
        pipe.srem(self._namespace_index(namespace), key)
        removed = pipe.execute()[0]
        return bool(removed)

    def clear(self, namespace: Optional[str] = None) -> int:
        if namespace is not None:
            keys = self._redis.smembers(self._namespace_index(namespace))
            if not keys:
                return 0
            pipe = self._redis.pipeline()
            for key in keys:
                pipe.delete(self._entry_key(key, namespace))
            pipe.delete(self._namespace_index(namespace))
            pipe.execute()
            return len(keys)

        removed = 0
        for batch in self._scan(f"{self._prefix}:*"):
            if batch:
                removed += self._redis.delete(*batch)
        return removed

    def touch(self, key: str, namespace: str = "default") -> None:
        entry = self.get(key, namespace)
        if entry is None:
            return
        entry.accessed_at = time.time()
        entry.hits += 1
        self.set(entry)

    def _scan(self, pattern: str, batch_size: int = 500) -> Iterator[List[str]]:
        """Yield keys in batches. ``SCAN`` never blocks the server the way
        ``KEYS`` does, which matters on a shared Redis."""
        cursor = 0
        while True:
            cursor, keys = self._redis.scan(cursor=cursor, match=pattern, count=batch_size)
            if keys:
                yield list(keys)
            if cursor == 0:
                return

    # ------------------------------------------------------------- inspection

    def count(self, namespace: Optional[str] = None) -> int:
        if namespace is not None:
            return int(self._redis.scard(self._namespace_index(namespace)))
        return sum(len(batch) for batch in self._scan(f"{self._prefix}:e:*"))

    def total_size(self, namespace: Optional[str] = None) -> int:
        return sum(entry.size_bytes for entry in self.iter_entries(namespace=namespace))

    def iter_entries(
        self,
        namespace: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CacheEntry]:
        pattern = f"{self._prefix}:e:{namespace or '*'}:*"
        collected: List[CacheEntry] = []
        for batch in self._scan(pattern):
            values = self._redis.mget(batch)
            for raw in values:
                if not raw:
                    continue
                try:
                    entry = CacheEntry.from_dict(json.loads(raw))
                except (ValueError, KeyError):
                    continue
                if provider is not None and entry.provider != provider:
                    continue
                if model is not None and entry.model != model:
                    continue
                collected.append(entry)

        collected.sort(key=lambda e: e.created_at, reverse=True)
        for entry in collected[:limit] if limit is not None else collected:
            yield entry

    # ------------------------------------------------------------ maintenance

    def invalidate(
        self,
        namespace: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        tag: Optional[str] = None,
        older_than: Optional[float] = None,
    ) -> int:
        if provider is None and model is None and tag is None and older_than is None:
            return self.clear(namespace)

        removed = 0
        for entry in list(self.iter_entries(namespace=namespace)):
            if provider is not None and entry.provider != provider:
                continue
            if model is not None and entry.model != model:
                continue
            if tag is not None and tag not in entry.tags:
                continue
            if older_than is not None and entry.created_at >= older_than:
                continue
            if self.delete(entry.key, entry.namespace):
                removed += 1
        return removed

    def purge_expired(self, now: Optional[float] = None) -> int:
        # Redis expires keys itself; this only cleans namespace index members
        # whose entry key has already been reaped.
        removed = 0
        for batch in self._scan(f"{self._prefix}:ns:*"):
            for index_key in batch:
                namespace = index_key.rsplit(":", 1)[-1]
                for key in list(self._redis.smembers(index_key)):
                    if not self._redis.exists(self._entry_key(key, namespace)):
                        self._redis.srem(index_key, key)
                        removed += 1
        return removed

    def enforce_limits(
        self, max_entries: Optional[int], max_size_bytes: Optional[int], policy: str
    ) -> int:
        if policy == "none" or (max_entries is None and max_size_bytes is None):
            return 0

        entries = list(self.iter_entries())
        if policy == "lru":
            entries.sort(key=lambda e: e.accessed_at)
        elif policy == "lfu":
            entries.sort(key=lambda e: (e.hits, e.accessed_at))
        else:
            entries.sort(key=lambda e: e.created_at)

        evicted = 0
        if max_entries is not None and len(entries) > max_entries:
            for entry in entries[: len(entries) - max_entries]:
                self.delete(entry.key, entry.namespace)
                evicted += 1
            entries = entries[len(entries) - max_entries :]

        if max_size_bytes is not None:
            total = sum(e.size_bytes for e in entries)
            for entry in entries:
                if total <= max_size_bytes:
                    break
                self.delete(entry.key, entry.namespace)
                total -= entry.size_bytes
                evicted += 1
        return evicted

    def close(self) -> None:
        # Older redis-py clients lack close(); failing to release a connection
        # is not worth raising from a teardown path.
        with contextlib.suppress(Exception):  # pragma: no cover - client-version dependent
            self._redis.close()
