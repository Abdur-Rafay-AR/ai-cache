"""The module-level public API.

Holds the process-wide engine that ``ai_cache.enable()`` installs, and exposes
the small set of functions most users ever touch. Everything here delegates to
:class:`~ai_cache.engine.CacheEngine`; applications wanting more than one cache
at a time should construct engines directly rather than going through these.
"""

from __future__ import annotations

import atexit
import contextlib
import threading
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

from ._types import CacheEntry
from .config import CacheConfig
from .engine import CacheEngine
from .errors import NotEnabledError
from .interceptors import InterceptorRegistry
from .observability import CacheEvent, configure_logging, logger
from .semantic import Embedder

__all__ = [
    "active_providers",
    "bypass",
    "clear",
    "configure",
    "disable",
    "enable",
    "entries",
    "get_engine",
    "get_stats",
    "invalidate",
    "is_enabled",
    "maintain",
    "on_event",
    "refresh",
    "scope",
]

_engine: Optional[CacheEngine] = None
_registry: Optional[InterceptorRegistry] = None
_lock = threading.RLock()


def enable(
    cache_dir: Optional[str] = None,
    ttl: Optional[Any] = None,
    *,
    backend: Optional[str] = None,
    namespace: Optional[str] = None,
    max_entries: Optional[int] = None,
    max_size_bytes: Optional[Any] = None,
    eviction: Optional[str] = None,
    providers: Optional[Sequence[str]] = None,
    semantic: Optional[bool] = None,
    similarity_threshold: Optional[float] = None,
    embedder: Optional[Embedder] = None,
    read_only: Optional[bool] = None,
    write_only: Optional[bool] = None,
    cache_non_deterministic: Optional[bool] = None,
    cache_streaming: Optional[bool] = None,
    redis_url: Optional[str] = None,
    verbose: Optional[bool] = None,
    config: Optional[CacheConfig] = None,
    **extra: Any,
) -> CacheEngine:
    """Turn on transparent caching for every installed LLM SDK.

    Safe to call more than once: a second call with different settings
    reconfigures the cache rather than layering a second set of patches.

    Args:
        cache_dir: Where the SQLite database lives. Defaults to ``~/.ai-cache``.
        ttl: Entry lifetime. Accepts seconds or a string like ``"30m"``,
            ``"12h"``, ``"7d"``. ``None`` means entries never expire.
        backend: ``"sqlite"`` (default), ``"memory"``, ``"redis"``,
            ``"tiered"``, or ``"null"``.
        namespace: Partition key. Entries in different namespaces never
            collide, which keeps test suites, tenants, or prompt versions
            isolated from one another.
        max_entries: Evict once the cache exceeds this many entries.
        max_size_bytes: Evict once stored payloads exceed this size. Accepts
            ``"500MB"``.
        eviction: ``"lru"`` (default), ``"lfu"``, ``"fifo"``, or ``"none"``.
        providers: Restrict interception to these providers.
        semantic: Also serve entries whose prompts are merely *similar*. Off by
            default; read the caveats in :mod:`ai_cache.semantic` first.
        similarity_threshold: Minimum cosine similarity for a semantic hit.
        embedder: Callable turning text into a vector. Defaults to a local,
            dependency-free hashing embedder.
        read_only: Serve hits but never write. Useful for reproducible replay.
        write_only: Populate the cache without serving from it, to warm it.
        cache_non_deterministic: Whether to cache calls that use sampling.
            Defaults to True; set False for strict correctness.
        cache_streaming: Record and replay streamed responses. Default True.
        redis_url: Connection URL, required when ``backend="redis"``.
        verbose: Log every cache decision to stderr.
        config: A fully-built :class:`CacheConfig`, overriding all of the above.

    Returns:
        The active :class:`~ai_cache.engine.CacheEngine`.

    Example:
        >>> import ai_cache
        >>> ai_cache.enable(ttl="24h", max_size_bytes="500MB")
        >>> # every OpenAI / Anthropic / Gemini call is now cached
    """
    global _engine, _registry

    with _lock:
        if config is None:
            config = CacheConfig.from_env(
                cache_dir=cache_dir,
                ttl=ttl,
                backend=backend,
                namespace=namespace,
                max_entries=max_entries,
                max_size_bytes=max_size_bytes,
                eviction=eviction,
                providers=providers,
                semantic=semantic,
                similarity_threshold=similarity_threshold,
                read_only=read_only,
                write_only=write_only,
                cache_non_deterministic=cache_non_deterministic,
                cache_streaming=cache_streaming,
                redis_url=redis_url,
                verbose=verbose,
                **extra,
            )

        if config.verbose or config.log_level:
            configure_logging(config.log_level or "DEBUG")

        if _engine is not None:
            # Reconfiguring: tear the old patches down first so the new engine
            # does not end up wrapped inside the previous one.
            _teardown()

        _engine = CacheEngine(config, embedder=embedder)
        _registry = InterceptorRegistry(_engine)
        activated = _registry.activate(config.providers)

        logger.debug(
            "ai-cache enabled (backend=%s, namespace=%s, providers=%s)",
            config.backend,
            config.namespace,
            ", ".join(activated) or "none",
        )
        return _engine


def disable() -> None:
    """Turn caching off and restore every patched SDK method.

    Idempotent. The stored data is left intact; use :func:`clear` to remove it.
    """
    with _lock:
        _teardown()


def _teardown() -> None:
    global _engine, _registry
    if _registry is not None:
        _registry.deactivate()
        _registry = None
    if _engine is not None:
        _engine.close()
        _engine = None


def is_enabled() -> bool:
    """Whether caching is currently active."""
    return _engine is not None


def get_engine(required: bool = True) -> Optional[CacheEngine]:
    """Return the process-wide engine.

    Args:
        required: Raise :class:`~ai_cache.errors.NotEnabledError` when caching
            is off. Pass ``False`` to get ``None`` instead.
    """
    if _engine is None and required:
        raise NotEnabledError()
    return _engine


def _require() -> CacheEngine:
    engine = get_engine(required=True)
    assert engine is not None
    return engine


def configure(**changes: Any) -> CacheEngine:
    """Change settings on the running cache without losing stored entries.

    Storage-affecting changes (``backend``, ``cache_dir``, ``redis_url``)
    rebuild the engine; everything else is applied in place.

    Example:
        >>> ai_cache.configure(ttl="1h", read_only=True)
    """
    engine = _require()
    new_config = engine.config.evolve(**changes)

    storage_keys = {"backend", "cache_dir", "redis_url", "semantic", "namespace"}
    if storage_keys & set(changes):
        return enable(config=new_config)

    engine.config = new_config
    engine.keys.ignore = new_config.ignore_params
    engine.keys.include_only = new_config.include_only_params
    return engine


def clear(namespace: Optional[str] = None) -> int:
    """Delete cached entries. Returns how many were removed.

    Args:
        namespace: Limit the deletion to one namespace. ``None`` clears all.
    """
    return _require().clear(namespace)


def invalidate(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    *,
    namespace: Optional[str] = None,
    tag: Optional[str] = None,
    older_than: Optional[Any] = None,
) -> int:
    """Delete entries matching every filter given. Returns the count.

    Args:
        provider: e.g. ``"openai"``.
        model: e.g. ``"gpt-4o"``.
        namespace: Restrict to one namespace.
        tag: Only entries written inside a ``scope(tags=[...])`` block.
        older_than: Age threshold; accepts seconds or ``"7d"``.

    Example:
        >>> ai_cache.invalidate(model="gpt-4o", older_than="7d")
    """
    from .config import _parse_duration

    return _require().invalidate(
        provider=provider,
        model=model,
        namespace=namespace,
        tag=tag,
        older_than=_parse_duration(older_than),
    )


def get_stats(prometheus: bool = False) -> Any:
    """Return cache effectiveness: hits, misses, tokens, and dollars saved.

    Args:
        prometheus: Return Prometheus exposition text instead of a dict.

    Example:
        >>> stats = ai_cache.get_stats()
        >>> print(f"{stats['hit_rate']:.0%} hit rate, ${stats['cost_saved_usd']:.2f} saved")
    """
    engine = _require()
    return engine.stats.to_prometheus() if prometheus else engine.get_stats()


def maintain() -> Dict[str, int]:
    """Force an expiry sweep and eviction pass now."""
    return _require().maintain()


def active_providers() -> List[str]:
    """Providers whose SDKs are currently patched."""
    return list(_registry.active_providers) if _registry else []


def entries(
    namespace: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    limit: Optional[int] = 100,
) -> List[CacheEntry]:
    """List stored entries, newest first, for inspection or export."""
    return list(_require().backend.iter_entries(namespace, provider, model, limit))


def on_event(listener: Callable[[CacheEvent], None]) -> Callable[[], None]:
    """Subscribe to cache events. Returns a function that unsubscribes.

    A listener that raises is logged and skipped, never propagated into the
    caller's LLM call.

    Example:
        >>> ai_cache.on_event(lambda e: print(e.status, e.model))
    """
    return _require().events.subscribe(listener)


@contextmanager
def bypass() -> Iterator[None]:
    """Skip the cache entirely inside this block, reading and writing nothing.

    Thread-local: bypassing in one worker does not affect any other.

    Example:
        >>> with ai_cache.bypass():
        ...     fresh = client.chat.completions.create(...)
    """
    engine = get_engine(required=False)
    if engine is None:
        yield
        return
    with engine.bypass():
        yield


@contextmanager
def refresh() -> Iterator[None]:
    """Ignore stored entries in this block, but overwrite them with fresh ones.

    The way to re-run a prompt against the live provider and update what is
    cached, without discarding the rest of the cache.
    """
    engine = get_engine(required=False)
    if engine is None:
        yield
        return
    with engine.refresh():
        yield


@contextmanager
def scope(
    namespace: Optional[str] = None,
    tags: Optional[Sequence[str]] = None,
    ttl: Optional[Any] = None,
) -> Iterator[None]:
    """Bind a namespace, tags, and/or TTL to calls made inside this block.

    Example:
        >>> with ai_cache.scope(namespace="eval-run-42", tags=["nightly"], ttl="1h"):
        ...     run_evaluation()
        >>> ai_cache.invalidate(tag="nightly")
    """
    from .config import _parse_duration

    engine = get_engine(required=False)
    if engine is None:
        yield
        return
    with engine.scope(namespace=namespace, tags=tags, ttl=_parse_duration(ttl)):
        yield


@atexit.register
def _shutdown() -> None:  # pragma: no cover - interpreter teardown
    """Close the backend cleanly so SQLite's WAL is checkpointed on exit."""
    engine = _engine
    if engine is not None:
        # Interpreter teardown makes almost anything possible; raising here
        # would produce noise on exit and help nobody.
        with contextlib.suppress(Exception):
            engine.backend.close()
