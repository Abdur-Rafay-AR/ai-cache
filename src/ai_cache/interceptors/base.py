"""Interceptor framework: safe monkey-patching plus streaming support.

The original library patched instance attributes and, in the Anthropic case, an
attribute that does not exist (``anthropic.Anthropic.messages.create`` -- the
``messages`` resource is created per client instance, so there is nothing to
read at class level). The resulting ``AttributeError`` was swallowed by a bare
``except``, and caching silently never happened.

Two rules avoid that class of failure here:

1. **Patch the class, not the instance.** Every client constructed after
   ``enable()`` -- and every one constructed before it -- routes through the
   same patched method.
2. **Never swallow a patch failure silently.** Missing SDKs are expected and
   skipped with a debug log; an SDK that is present but shaped unexpectedly
   produces a warning, because that means caching is quietly not working.

:class:`PatchSet` records every ``(owner, attribute, original)`` triple it
installs, so ``deactivate()`` restores the exact previous state -- including
restoring nothing when the attribute did not previously exist.
"""

from __future__ import annotations

import functools
import inspect
import threading
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .._types import CacheStatus
from ..engine import CacheEngine
from ..observability import logger
from ..serialization import restore_response, serialize_response

__all__ = ["BaseInterceptor", "PatchSet", "StreamRecorder", "AsyncStreamRecorder"]

_MISSING = object()


class PatchSet:
    """Tracks installed monkey-patches so they can be undone exactly."""

    def __init__(self) -> None:
        self._patches: List[Tuple[Any, str, Any]] = []
        self._lock = threading.Lock()

    def apply(self, owner: Any, attribute: str, replacement: Callable) -> bool:
        """Install ``replacement`` on ``owner.attribute``. Returns success."""
        original = getattr(owner, attribute, _MISSING)
        if original is _MISSING:
            logger.debug("Nothing to patch: %r has no attribute %s", owner, attribute)
            return False
        if getattr(original, "__ai_cache_patched__", False):
            logger.debug("%s.%s is already patched; skipping", owner, attribute)
            return False

        replacement.__ai_cache_patched__ = True  # type: ignore[attr-defined]
        replacement.__ai_cache_original__ = original  # type: ignore[attr-defined]
        try:
            setattr(owner, attribute, replacement)
        except (AttributeError, TypeError) as exc:
            logger.warning("Could not patch %s.%s: %s", owner, attribute, exc)
            return False

        with self._lock:
            self._patches.append((owner, attribute, original))
        return True

    def revert(self) -> int:
        """Restore every patched attribute, newest first. Returns the count."""
        with self._lock:
            patches = list(reversed(self._patches))
            self._patches.clear()

        restored = 0
        for owner, attribute, original in patches:
            try:
                if original is _MISSING:
                    delattr(owner, attribute)
                else:
                    setattr(owner, attribute, original)
                restored += 1
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Could not restore %s.%s: %s", owner, attribute, exc)
        return restored

    def __len__(self) -> int:
        with self._lock:
            return len(self._patches)


class StreamRecorder:
    """Proxies a streaming response, accumulating chunks for later replay.

    Streaming is where naive caching breaks: the SDK returns an iterator, and
    reading it to cache the content would consume it before the caller sees
    anything. This wrapper is a pass-through -- each chunk is yielded onward the
    instant it arrives, so time-to-first-token is unchanged -- while a copy
    accumulates. The cache write happens only after the stream completes
    normally, so an interrupted or errored stream is never stored as if it were
    a complete answer.

    Context-manager and ``close()`` protocols are forwarded, because SDK stream
    objects are commonly used in ``with`` blocks and hold network resources.
    """

    def __init__(self, stream: Any, on_complete: Callable[[List[Any]], None]) -> None:
        self._stream = stream
        self._on_complete = on_complete
        self._chunks: List[Any] = []
        self._finished = False

    def __iter__(self) -> "StreamRecorder":
        return self

    def __next__(self) -> Any:
        try:
            chunk = next(self._stream)
        except StopIteration:
            self._complete()
            raise
        self._chunks.append(chunk)
        return chunk

    def _complete(self) -> None:
        if self._finished:
            return
        self._finished = True
        try:
            self._on_complete(self._chunks)
        except Exception:  # pragma: no cover - never break the caller's stream
            logger.warning("Failed to cache streamed response", exc_info=True)

    def __enter__(self) -> "StreamRecorder":
        enter = getattr(self._stream, "__enter__", None)
        if callable(enter):
            enter()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        exit_fn = getattr(self._stream, "__exit__", None)
        if callable(exit_fn):
            exit_fn(*exc_info)

    def close(self) -> None:
        close = getattr(self._stream, "close", None)
        if callable(close):
            close()

    def __getattr__(self, item: str) -> Any:
        """Forward SDK-specific helpers (``text_stream``, ``get_final_message``)."""
        return getattr(self._stream, item)


class AsyncStreamRecorder:
    """Async counterpart to :class:`StreamRecorder`."""

    def __init__(self, stream: Any, on_complete: Callable[[List[Any]], None]) -> None:
        self._stream = stream
        self._on_complete = on_complete
        self._chunks: List[Any] = []
        self._finished = False

    def __aiter__(self) -> "AsyncStreamRecorder":
        return self

    async def __anext__(self) -> Any:
        try:
            chunk = await self._stream.__anext__()
        except StopAsyncIteration:
            self._complete()
            raise
        self._chunks.append(chunk)
        return chunk

    def _complete(self) -> None:
        if self._finished:
            return
        self._finished = True
        try:
            self._on_complete(self._chunks)
        except Exception:  # pragma: no cover
            logger.warning("Failed to cache streamed response", exc_info=True)

    async def __aenter__(self) -> "AsyncStreamRecorder":
        enter = getattr(self._stream, "__aenter__", None)
        if callable(enter):
            await enter()
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        exit_fn = getattr(self._stream, "__aexit__", None)
        if callable(exit_fn):
            await exit_fn(*exc_info)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._stream, item)


class ReplayStream:
    """Replays cached chunks, satisfying both sync and async iteration.

    Returned in place of a live stream on a cache hit. Supporting both protocols
    from one object means the interceptor does not need to know whether the
    original call site was ``for chunk in`` or ``async for chunk in``.
    """

    def __init__(self, chunks: Sequence[Any]) -> None:
        self._chunks = list(chunks)
        self._index = 0

    def __iter__(self) -> "ReplayStream":
        self._index = 0
        return self

    def __next__(self) -> Any:
        if self._index >= len(self._chunks):
            raise StopIteration
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk

    def __aiter__(self) -> "ReplayStream":
        self._index = 0
        return self

    async def __anext__(self) -> Any:
        if self._index >= len(self._chunks):
            raise StopAsyncIteration
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk

    def __enter__(self) -> "ReplayStream":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        return None

    async def __aenter__(self) -> "ReplayStream":
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        return None

    def close(self) -> None:
        return None

    def __len__(self) -> int:
        return len(self._chunks)


class BaseInterceptor(ABC):
    """Base class for provider integrations.

    Subclasses declare which SDK symbols to patch and how to read a request;
    the shared logic here handles lookup, storage, streaming, and errors
    identically for every provider.
    """

    #: Lower-case provider identifier stored on every cache entry.
    provider: str = "unknown"

    #: Import path of the SDK, checked before any patching is attempted.
    module_name: str = ""

    def __init__(self, engine: CacheEngine) -> None:
        self.engine = engine
        self.patches = PatchSet()
        self._active = False

    # ------------------------------------------------------------- lifecycle

    @abstractmethod
    def install(self) -> bool:
        """Install patches. Returns whether anything was patched."""

    def activate(self) -> bool:
        """Patch the SDK if it is importable and not already patched."""
        if self._active:
            return True
        try:
            __import__(self.module_name)
        except ImportError:
            logger.debug("%s not installed; skipping its interceptor", self.module_name)
            return False
        except Exception as exc:  # pragma: no cover - broken installs
            logger.warning("Could not import %s: %s", self.module_name, exc)
            return False

        try:
            patched = self.install()
        except Exception as exc:
            logger.warning(
                "Failed to install the %s interceptor (%s). Calls to this provider "
                "will not be cached; please report this with your SDK version.",
                self.provider,
                exc,
            )
            self.patches.revert()
            return False

        self._active = patched
        if patched:
            logger.debug("%s interceptor active (%d patches)", self.provider, len(self.patches))
        return patched

    def deactivate(self) -> None:
        """Restore the SDK to its pre-patch state."""
        self.patches.revert()
        self._active = False

    @property
    def active(self) -> bool:
        return self._active

    # --------------------------------------------------------- request shape

    @abstractmethod
    def extract_model(self, args: tuple, kwargs: dict, instance: Any = None) -> str:
        """Return the model identifier for this call."""

    def extract_request(self, args: tuple, kwargs: dict, instance: Any = None) -> Dict[str, Any]:
        """Return the parameters that define this request's identity.

        The default keeps every keyword argument and lets
        :class:`~ai_cache.keys.KeyBuilder` filter the volatile ones. That is
        deliberately inclusive: a provider adding a new response-shaping
        parameter should fragment the cache (a correctness-preserving miss)
        rather than be ignored (a wrong hit).
        """
        return dict(kwargs)

    @staticmethod
    def is_streaming(kwargs: dict) -> bool:
        return bool(kwargs.get("stream", False))

    # ------------------------------------------------------------ call logic

    @staticmethod
    def _copy_metadata(wrapper: Callable, original: Callable) -> Callable:
        """Apply ``functools.wraps`` without letting it abort an install.

        ``wraps`` raises on callables whose ``__name__`` is not a string --
        proxies and other exotic objects SDKs sometimes expose. Losing the
        cosmetic metadata is an acceptable outcome; losing caching for an
        entire provider because of it is not.
        """
        try:
            return functools.wraps(original)(wrapper)
        except (AttributeError, TypeError):
            return wrapper

    def wrap_sync(self, original: Callable, instance_aware: bool = True) -> Callable:
        """Build the cached replacement for a synchronous SDK method."""

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            instance = args[0] if instance_aware and args else None
            call_args = args[1:] if instance_aware and args else args
            return self._dispatch_sync(original, instance, args, call_args, kwargs)

        return self._copy_metadata(wrapper, original)

    def _dispatch_sync(
        self,
        original: Callable,
        instance: Any,
        full_args: tuple,
        call_args: tuple,
        kwargs: dict,
    ) -> Any:
        streaming = self.is_streaming(kwargs)
        if streaming and not self.engine.config.cache_streaming:
            return original(*full_args, **kwargs)

        # Reading the request and deriving its key must both be inside the
        # guard: canonicalization is where unkeyable arguments (generators,
        # unserializable objects) are detected, and a cache that cannot key a
        # request must pass it through rather than block it.
        try:
            model = self.extract_model(call_args, kwargs, instance)
            request = self.extract_request(call_args, kwargs, instance)
            key = self.engine.build_key(self.provider, model, request)
        except Exception as exc:
            logger.debug("Cannot key %s call (%s); passing through", self.provider, exc)
            return original(*full_args, **kwargs)

        result = self.engine.lookup(self.provider, model, request, key=key)

        if result:
            entry = result.entry
            assert entry is not None
            if streaming:
                return ReplayStream(
                    [restore_response(c) for c in entry.payload.get("chunks", [])]
                )
            return restore_response(entry.payload)

        response = original(*full_args, **kwargs)

        if streaming:
            return StreamRecorder(
                response,
                lambda chunks: self._store_stream(model, request, chunks, key),
            )

        self.engine.store(self.provider, model, request, response, key=key)
        return response

    def wrap_async(self, original: Callable, instance_aware: bool = True) -> Callable:
        """Build the cached replacement for an ``async def`` SDK method."""

        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            instance = args[0] if instance_aware and args else None
            call_args = args[1:] if instance_aware and args else args

            streaming = self.is_streaming(kwargs)
            if streaming and not self.engine.config.cache_streaming:
                return await original(*args, **kwargs)

            try:
                model = self.extract_model(call_args, kwargs, instance)
                request = self.extract_request(call_args, kwargs, instance)
                key = self.engine.build_key(self.provider, model, request)
            except Exception as exc:
                logger.debug("Cannot key %s call (%s); passing through", self.provider, exc)
                return await original(*args, **kwargs)

            result = self.engine.lookup(self.provider, model, request, key=key)

            if result:
                entry = result.entry
                assert entry is not None
                if streaming:
                    return ReplayStream(
                        [restore_response(c) for c in entry.payload.get("chunks", [])]
                    )
                return restore_response(entry.payload)

            response = await original(*args, **kwargs)

            if streaming:
                return AsyncStreamRecorder(
                    response,
                    lambda chunks: self._store_stream(model, request, chunks, key),
                )

            self.engine.store(self.provider, model, request, response, key=key)
            return response

        return self._copy_metadata(wrapper, original)

    def _store_stream(
        self, model: str, request: Dict[str, Any], chunks: List[Any], key: str
    ) -> None:
        """Persist a completed stream as an ordered list of serialized chunks."""
        if not chunks:
            return
        payload = {
            "__ai_cache_version__": 1,
            "__class__": "ai_cache.interceptors.base:ReplayStream",
            "streaming": True,
            "chunks": [serialize_response(chunk) for chunk in chunks],
            "data": {},
        }
        self.engine.store(
            self.provider, model, request, None, key=key, payload=payload
        )

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        state = "active" if self._active else "inactive"
        return f"<{type(self).__name__} {state} patches={len(self.patches)}>"
