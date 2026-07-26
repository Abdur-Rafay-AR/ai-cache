"""The cache engine: policy, lookup, storage, and accounting.

Everything provider-agnostic lives here. Interceptors hand the engine a
``(provider, model, request)`` triple and get back either a stored response or
a miss; they hand back responses to store. The engine owns:

* key derivation and the determinism policy,
* read/write gating (``read_only``, ``write_only``, ``no_cache``),
* TTL, eviction, and size limits,
* semantic fallback,
* token/cost accounting and event emission.

Keeping this separate from the monkey-patching layer is what makes the whole
library testable: the entire policy surface can be exercised without importing
a single provider SDK.
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence

from . import pricing
from ._types import CacheEntry, CacheStatus, LookupResult, Usage
from .backends import CacheBackend, build_backend
from .config import CacheConfig
from .errors import BackendError, SerializationError
from .keys import KeyBuilder, prompt_excerpt
from .observability import CacheEvent, EventBus, logger
from .semantic import Embedder, SemanticIndex, hashing_embedder
from .serialization import extract_usage, restore_response, serialize_response
from .stats import StatsCollector

__all__ = ["CacheEngine"]

#: Maintenance (expiry sweep + limit enforcement) runs at most this often, so a
#: hot loop does not pay for a full sweep on every single write.
_MAINTENANCE_INTERVAL_SECONDS = 30.0


class _Overrides(threading.local):
    """Per-thread scope flags set by context managers.

    Thread-local because ``with ai_cache.bypass():`` in one worker must not
    disable caching for every other worker in the pool.
    """

    def __init__(self) -> None:
        self.bypass = False
        self.refresh = False
        self.namespace: Optional[str] = None
        self.tags: tuple = ()
        self.ttl: Optional[float] = None


class CacheEngine:
    """Owns cache policy and storage for one configuration."""

    def __init__(
        self,
        config: Optional[CacheConfig] = None,
        *,
        backend: Optional[CacheBackend] = None,
        embedder: Optional[Embedder] = None,
    ) -> None:
        self.config = config or CacheConfig()
        self.backend = backend or build_backend(self.config)
        self.stats = StatsCollector()
        self.events = EventBus()
        self.keys = KeyBuilder(
            version=self.config.key_version,
            ignore=self.config.ignore_params,
            include_only=self.config.include_only_params,
            namespace=self.config.namespace,
        )
        self._overrides = _Overrides()
        self._last_maintenance = 0.0
        self._maintenance_lock = threading.Lock()

        self.semantic: Optional[SemanticIndex] = None
        if self.config.semantic:
            self.semantic = SemanticIndex(
                embedder or hashing_embedder(),
                threshold=self.config.similarity_threshold,
                max_candidates=self.config.semantic_candidates,
            )

    # ------------------------------------------------------------------ scope

    @property
    def namespace(self) -> str:
        return self._overrides.namespace or self.config.namespace

    @contextmanager
    def bypass(self) -> Iterator[None]:
        """Within this block, neither read from nor write to the cache."""
        previous = self._overrides.bypass
        self._overrides.bypass = True
        try:
            yield
        finally:
            self._overrides.bypass = previous

    @contextmanager
    def refresh(self) -> Iterator[None]:
        """Within this block, ignore stored entries but overwrite them.

        The way to re-run a prompt against the live provider and update what is
        cached, without discarding the rest of the cache.
        """
        previous = self._overrides.refresh
        self._overrides.refresh = True
        try:
            yield
        finally:
            self._overrides.refresh = previous

    @contextmanager
    def scope(
        self,
        namespace: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
        ttl: Optional[float] = None,
    ) -> Iterator[None]:
        """Bind a namespace, tags, and/or TTL to calls made in this block.

        Namespaces partition the cache -- useful for isolating one test suite,
        tenant, or prompt-template version from another. Tags allow targeted
        invalidation later (``invalidate(tag="checkout-flow")``).
        """
        previous = (
            self._overrides.namespace,
            self._overrides.tags,
            self._overrides.ttl,
        )
        if namespace is not None:
            self._overrides.namespace = namespace
        if tags is not None:
            self._overrides.tags = tuple(tags)
        if ttl is not None:
            self._overrides.ttl = ttl
        try:
            yield
        finally:
            (
                self._overrides.namespace,
                self._overrides.tags,
                self._overrides.ttl,
            ) = previous

    # ----------------------------------------------------------------- policy

    def _should_read(self) -> bool:
        return (
            self.config.enabled
            and not self._overrides.bypass
            and not self._overrides.refresh
            and not self.config.write_only
        )

    def _should_write(self, request: Mapping[str, Any]) -> "tuple[bool, Optional[str]]":
        """Whether to store a response, and why not when the answer is no."""
        if not self.config.enabled or self._overrides.bypass:
            return False, "bypassed"
        if self.config.read_only:
            return False, "read_only"
        if not self.config.cache_non_deterministic and not KeyBuilder.is_deterministic(
            request
        ):
            return False, "non_deterministic"
        return True, None

    def build_key(
        self,
        provider: str,
        model: str,
        request: Mapping[str, Any],
        extra: Optional[Mapping[str, Any]] = None,
    ) -> str:
        return self.keys.build(provider, model, request, namespace=self.namespace, extra=extra)

    # ----------------------------------------------------------------- lookup

    def lookup(
        self,
        provider: str,
        model: str,
        request: Mapping[str, Any],
        *,
        key: Optional[str] = None,
    ) -> LookupResult:
        """Attempt to serve ``request`` from storage.

        Never raises on backend trouble: a cache that fails must degrade to a
        miss, letting the real provider call proceed, rather than taking down
        the application it was added to speed up.
        """
        started = time.perf_counter()

        if not self._should_read():
            reason = "refresh" if self._overrides.refresh else "disabled"
            self._emit(CacheStatus.BYPASS, provider, model, key or "", reason=reason)
            return LookupResult(CacheStatus.BYPASS, reason=reason)

        cache_key = key or self.build_key(provider, model, request)

        try:
            entry = self.backend.get(cache_key, self.namespace)
        except BackendError as exc:
            logger.warning("Cache read failed (%s); treating as a miss", exc)
            return LookupResult(CacheStatus.MISS, reason="backend_error")

        latency_ms = (time.perf_counter() - started) * 1000

        if entry is not None:
            if entry.is_expired():
                self.backend.delete(cache_key, self.namespace)
                self._record(provider, model, CacheStatus.EXPIRED, latency_ms)
                self._emit(CacheStatus.EXPIRED, provider, model, cache_key)
                return LookupResult(CacheStatus.EXPIRED, entry=entry, reason="expired")

            self.backend.touch(cache_key, self.namespace)
            cost = entry.cost_usd or pricing.estimate_cost(model, entry.usage)
            self._record(
                provider, model, CacheStatus.HIT, latency_ms, usage=entry.usage, cost=cost
            )
            self._emit(
                CacheStatus.HIT,
                provider,
                model,
                cache_key,
                latency_ms=latency_ms,
                cost_saved=cost,
                usage=entry.usage,
            )
            return LookupResult(CacheStatus.HIT, entry=entry)

        semantic_result = self._semantic_lookup(provider, model, request, started)
        if semantic_result is not None:
            return semantic_result

        self._record(provider, model, CacheStatus.MISS, latency_ms)
        self._emit(CacheStatus.MISS, provider, model, cache_key, latency_ms=latency_ms)
        return LookupResult(CacheStatus.MISS)

    def _semantic_lookup(
        self,
        provider: str,
        model: str,
        request: Mapping[str, Any],
        started: float,
    ) -> Optional[LookupResult]:
        if self.semantic is None:
            return None
        candidates_source = getattr(self.backend, "iter_embeddings", None)
        if candidates_source is None:
            return None

        text = self.semantic.text_for(dict(request))
        vector = self.semantic.embed(text)
        if vector is None:
            return None

        try:
            candidates = candidates_source(
                self.namespace, provider, model, self.config.semantic_candidates
            )
            match = self.semantic.search(vector, candidates)
        except Exception as exc:  # pragma: no cover - backend dependent
            logger.warning("Semantic lookup failed (%s); falling back to a miss", exc)
            return None

        if match is None:
            return None

        entry, similarity = match
        if entry.is_expired():
            self.backend.delete(entry.key, entry.namespace)
            return None

        latency_ms = (time.perf_counter() - started) * 1000
        cost = entry.cost_usd or pricing.estimate_cost(model, entry.usage)
        self.backend.touch(entry.key, entry.namespace)
        self._record(
            provider, model, CacheStatus.SEMANTIC_HIT, latency_ms, usage=entry.usage, cost=cost
        )
        self._emit(
            CacheStatus.SEMANTIC_HIT,
            provider,
            model,
            entry.key,
            latency_ms=latency_ms,
            similarity=similarity,
            cost_saved=cost,
            usage=entry.usage,
        )
        return LookupResult(CacheStatus.SEMANTIC_HIT, entry=entry, similarity=similarity)

    # ------------------------------------------------------------------ store

    def store(
        self,
        provider: str,
        model: str,
        request: Mapping[str, Any],
        response: Any,
        *,
        key: Optional[str] = None,
        payload: Optional[Any] = None,
    ) -> Optional[CacheEntry]:
        """Persist ``response``. Returns the entry, or ``None`` if not stored."""
        allowed, reason = self._should_write(request)
        if not allowed:
            if reason == "non_deterministic":
                logger.debug(
                    "Not caching %s/%s: sampling is enabled (%s) and "
                    "cache_non_deterministic=False",
                    provider,
                    model,
                    KeyBuilder.sampling_summary(request),
                )
            return None

        cache_key = key or self.build_key(provider, model, request)

        try:
            envelope = payload if payload is not None else serialize_response(response)
        except SerializationError as exc:
            logger.warning("Cannot serialize %s response: %s", provider, exc)
            return None

        encoded_size = len(json.dumps(envelope, default=str).encode("utf-8"))
        if (
            self.config.max_payload_bytes is not None
            and encoded_size > self.config.max_payload_bytes
        ):
            logger.debug(
                "Skipping cache write: payload %d bytes exceeds max_payload_bytes %d",
                encoded_size,
                self.config.max_payload_bytes,
            )
            return None

        usage = extract_usage(envelope)
        ttl = self._overrides.ttl if self._overrides.ttl is not None else self.config.ttl
        now = time.time()

        entry = CacheEntry(
            key=cache_key,
            namespace=self.namespace,
            provider=provider,
            model=model,
            payload=envelope,
            created_at=now,
            accessed_at=now,
            expires_at=(now + ttl) if ttl else None,
            usage=usage,
            cost_usd=pricing.estimate_cost(model, usage),
            size_bytes=encoded_size,
            tags=list(self._overrides.tags),
            prompt_digest=(
                prompt_excerpt(request) if self.config.collect_prompt_excerpts else None
            ),
            embedding=self._embed_request(request),
        )

        try:
            self.backend.set(entry)
        except BackendError as exc:
            logger.warning("Cache write failed (%s); continuing uncached", exc)
            return None

        self.stats.record_write(provider, model)
        self._maybe_maintain()
        return entry

    def _embed_request(self, request: Mapping[str, Any]) -> Optional[List[float]]:
        if self.semantic is None:
            return None
        return self.semantic.embed(self.semantic.text_for(dict(request)))

    # ------------------------------------------------------------ maintenance

    def _maybe_maintain(self) -> None:
        """Sweep expired entries and enforce limits, at most every 30 seconds.

        Doing this inline on a throttle avoids both a background thread (which
        would complicate shutdown and fork semantics) and the cost of a full
        sweep on every write.
        """
        now = time.time()
        if now - self._last_maintenance < _MAINTENANCE_INTERVAL_SECONDS:
            return
        if not self._maintenance_lock.acquire(blocking=False):
            return
        try:
            self._last_maintenance = now
            self.maintain()
        finally:
            self._maintenance_lock.release()

    def maintain(self) -> Dict[str, int]:
        """Run expiry and eviction now. Returns what was removed."""
        try:
            expired = self.backend.purge_expired()
            evicted = self.backend.enforce_limits(
                self.config.max_entries, self.config.max_size_bytes, self.config.eviction
            )
        except BackendError as exc:  # pragma: no cover - backend dependent
            logger.warning("Cache maintenance failed: %s", exc)
            return {"expired": 0, "evicted": 0}

        if evicted:
            self.stats.record_evictions(evicted)
        if expired or evicted:
            logger.debug("Maintenance removed %d expired, %d evicted", expired, evicted)
        return {"expired": expired, "evicted": evicted}

    # ------------------------------------------------------------ management

    def clear(self, namespace: Optional[str] = None) -> int:
        return self.backend.clear(namespace)

    def invalidate(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        namespace: Optional[str] = None,
        tag: Optional[str] = None,
        older_than: Optional[float] = None,
    ) -> int:
        cutoff = time.time() - older_than if older_than is not None else None
        return self.backend.invalidate(
            namespace=namespace, provider=provider, model=model, tag=tag, older_than=cutoff
        )

    def get_stats(self) -> Dict[str, Any]:
        """Runtime counters merged with backend storage facts."""
        snapshot = self.stats.snapshot()
        try:
            snapshot["storage"] = self.backend.stats()
            aggregate = getattr(self.backend, "aggregate", None)
            if callable(aggregate):
                snapshot["storage"].update(aggregate())
        except Exception as exc:  # pragma: no cover - backend dependent
            snapshot["storage"] = {"error": str(exc)}
        snapshot["config"] = self.config.describe()
        return snapshot

    def close(self) -> None:
        self.backend.close()
        self.events.clear()

    # ------------------------------------------------------------- internals

    def _record(
        self,
        provider: str,
        model: str,
        status: CacheStatus,
        latency_ms: float,
        usage: Optional[Usage] = None,
        cost: float = 0.0,
    ) -> None:
        self.stats.record_lookup(
            provider,
            model,
            status,
            latency_ms=latency_ms,
            usage=usage,
            cost_usd=cost,
            priced=pricing.is_known(model),
        )

    def _emit(
        self,
        status: CacheStatus,
        provider: str,
        model: str,
        key: str,
        *,
        latency_ms: float = 0.0,
        similarity: Optional[float] = None,
        cost_saved: float = 0.0,
        usage: Optional[Usage] = None,
        reason: Optional[str] = None,
    ) -> None:
        if not len(self.events) and not logger.isEnabledFor(10):
            return  # Nobody is listening; skip building the event.
        self.events.emit(
            CacheEvent(
                status=status,
                provider=provider,
                model=model,
                key=key,
                latency_ms=latency_ms,
                similarity=similarity,
                cost_saved_usd=cost_saved,
                usage=usage,
                reason=reason,
                namespace=self.namespace,
            )
        )

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return (
            f"<CacheEngine backend={self.config.backend} "
            f"namespace={self.config.namespace} entries={self.backend.count()}>"
        )
