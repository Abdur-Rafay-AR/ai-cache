"""Decorators for caching functions the interceptors cannot see.

Monkey-patching covers direct SDK calls, but plenty of LLM work happens behind
an abstraction: a LangChain chain, an agent step, a retrieval pipeline, or a
provider with no interceptor. :func:`cached` caches at that boundary instead,
using the same engine, statistics, and storage as everything else.

It also caches *more* than the SDK call -- prompt construction, parsing,
post-processing -- so it is often the higher-leverage place to cache::

    @ai_cache.cached(ttl="1h")
    def summarize(document: str, style: str = "brief") -> str:
        response = client.chat.completions.create(...)
        return parse(response.choices[0].message.content)
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Optional, Sequence, TypeVar, Union, cast

from ._types import CacheStatus
from .engine import CacheEngine
from .observability import logger

__all__ = ["cached", "cached_async"]

F = TypeVar("F", bound=Callable[..., Any])


def _bind_arguments(func: Callable, args: tuple, kwargs: dict) -> dict:
    """Normalize a call into ``{parameter: value}``, applying defaults.

    Without this, ``f(1)`` and ``f(x=1)`` would key differently despite being
    the same call, and a default value changing between releases would silently
    reuse entries computed under the old default.
    """
    try:
        bound = inspect.signature(func).bind(*args, **kwargs)
        bound.apply_defaults()
        return dict(bound.arguments)
    except (TypeError, ValueError):
        # Signatures that cannot be introspected (some C functions, exotic
        # decorators) still get a usable, if less normalized, key.
        return {"args": list(args), "kwargs": kwargs}


def cached(
    _func: Optional[F] = None,
    *,
    ttl: Optional[Any] = None,
    namespace: Optional[str] = None,
    tags: Optional[Sequence[str]] = None,
    key: Optional[Callable[..., str]] = None,
    ignore: Optional[Sequence[str]] = None,
    engine: Optional[CacheEngine] = None,
) -> Union[F, Callable[[F], F]]:
    """Cache a function's return value, keyed on its arguments.

    Works on both ``def`` and ``async def`` functions. When caching is not
    enabled the wrapper is a transparent pass-through, so decorated code runs
    unchanged in environments that never call :func:`ai_cache.enable`.

    Args:
        ttl: Override the global entry lifetime for this function.
        namespace: Store entries under a separate partition.
        tags: Attach tags for later targeted invalidation.
        key: Custom key function receiving the original arguments. Use it when
            an argument is unhashable, irrelevant, or too large to canonicalize.
        ignore: Parameter names to exclude from the key -- typically clients,
            sessions, or callbacks whose identity changes per process.
        engine: Use a specific engine instead of the process-wide one.

    Returns:
        The wrapped function, with a ``__wrapped__`` attribute preserved and a
        ``cache_clear()`` helper attached.

    Example:
        >>> @ai_cache.cached(ttl="1h", ignore=["client"])
        ... def classify(text: str, client=None) -> str:
        ...     return client.chat.completions.create(...).choices[0].message.content
    """
    ignored = set(ignore or ())

    def decorate(func: F) -> F:
        provider = "function"
        model = f"{func.__module__}.{func.__qualname__}"

        def resolve_engine() -> Optional[CacheEngine]:
            if engine is not None:
                return engine
            from .core import get_engine

            return get_engine(required=False)

        def build_request(args: tuple, kwargs: dict) -> dict:
            if key is not None:
                return {"__key__": key(*args, **kwargs)}
            arguments = _bind_arguments(func, args, kwargs)
            return {k: v for k, v in arguments.items() if k not in ignored}

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                active = resolve_engine()
                if active is None:
                    return await func(*args, **kwargs)

                request = build_request(args, kwargs)
                with active.scope(namespace=namespace, tags=tags, ttl=_ttl_seconds(ttl)):
                    result = active.lookup(provider, model, request)
                    if result and result.entry is not None:
                        return _unwrap(result.entry.payload)
                    value = await func(*args, **kwargs)
                    active.store(
                        provider, model, request, None, payload=_wrap_value(value)
                    )
                    return value

            wrapper: Any = async_wrapper
        else:

            @functools.wraps(func)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                active = resolve_engine()
                if active is None:
                    return func(*args, **kwargs)

                request = build_request(args, kwargs)
                with active.scope(namespace=namespace, tags=tags, ttl=_ttl_seconds(ttl)):
                    result = active.lookup(provider, model, request)
                    if result and result.entry is not None:
                        return _unwrap(result.entry.payload)
                    value = func(*args, **kwargs)
                    active.store(
                        provider, model, request, None, payload=_wrap_value(value)
                    )
                    return value

            wrapper = sync_wrapper

        def cache_clear() -> int:
            """Drop every entry produced by this function."""
            active = resolve_engine()
            if active is None:
                return 0
            return active.invalidate(provider=provider, model=model)

        wrapper.cache_clear = cache_clear  # type: ignore[attr-defined]
        wrapper.cache_key = lambda *a, **k: (  # type: ignore[attr-defined]
            (resolve_engine() or _NullKeyer()).build_key(provider, model, build_request(a, k))
        )
        return cast(F, wrapper)

    if _func is not None:
        return decorate(_func)
    return decorate


#: ``cached`` already handles coroutine functions; this alias exists because
#: users reasonably look for it by name.
cached_async = cached


class _NullKeyer:
    """Stands in for an engine when computing a key with caching disabled."""

    @staticmethod
    def build_key(provider: str, model: str, request: dict) -> str:
        from .keys import KeyBuilder

        return KeyBuilder().build(provider, model, request)


def _ttl_seconds(ttl: Any) -> Optional[float]:
    from .config import _parse_duration

    return _parse_duration(ttl)


def _wrap_value(value: Any) -> dict:
    """Store a plain return value in the standard envelope format."""
    from .serialization import serialize_response

    try:
        return serialize_response(value)
    except Exception:
        logger.debug("Return value is not serializable; skipping cache write")
        raise


def _unwrap(payload: Any) -> Any:
    from .serialization import restore_response

    return restore_response(payload)
