"""Logging and the event-hook system.

Applications integrating a cache need to answer "did that call hit?" without
reading the library's source. Two mechanisms exist for that:

* A standard :mod:`logging` logger named ``ai_cache``, silent by default via a
  ``NullHandler`` so importing the library never prints anything uninvited.
* Typed events delivered to user callbacks, which can drive metrics, tracing
  spans, or a debug overlay.

Hook failures are logged and swallowed. A broken metrics callback must never
turn a working cache lookup into an application error.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ._types import CacheStatus, Usage

__all__ = ["CacheEvent", "EventBus", "logger", "configure_logging"]

logger = logging.getLogger("ai_cache")
logger.addHandler(logging.NullHandler())


def configure_logging(level: "str | int" = "INFO", *, fmt: Optional[str] = None) -> None:
    """Attach a stream handler to the ``ai_cache`` logger.

    Called automatically when ``verbose=True`` is passed to
    :func:`ai_cache.enable`. Safe to call twice -- a second call replaces the
    handler rather than duplicating output.
    """
    for handler in list(logger.handlers):
        if getattr(handler, "_ai_cache_handler", False):
            logger.removeHandler(handler)

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(fmt or "[ai-cache] %(levelname)s %(message)s"))
    handler._ai_cache_handler = True  # type: ignore[attr-defined]
    logger.addHandler(handler)
    logger.setLevel(level if isinstance(level, int) else str(level).upper())


@dataclass
class CacheEvent:
    """One observation about a cache interaction."""

    status: CacheStatus
    provider: str
    model: str
    key: str
    latency_ms: float = 0.0
    similarity: Optional[float] = None
    cost_saved_usd: float = 0.0
    usage: Optional[Usage] = None
    reason: Optional[str] = None
    namespace: str = "default"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": str(self.status),
            "provider": self.provider,
            "model": self.model,
            "key": self.key[:16],
            "latency_ms": round(self.latency_ms, 3),
            "similarity": self.similarity,
            "cost_saved_usd": round(self.cost_saved_usd, 6),
            "usage": self.usage.to_dict() if self.usage else None,
            "reason": self.reason,
            "namespace": self.namespace,
            **self.metadata,
        }

    def describe(self) -> str:
        """Single-line human summary used by verbose logging."""
        bits = [f"{self.status.value.upper():<13}", f"{self.provider}/{self.model}"]
        bits.append(f"key={self.key[:12]}")
        if self.similarity is not None:
            bits.append(f"sim={self.similarity:.3f}")
        if self.cost_saved_usd:
            bits.append(f"saved=${self.cost_saved_usd:.6f}")
        if self.latency_ms:
            bits.append(f"{self.latency_ms:.1f}ms")
        if self.reason:
            bits.append(f"({self.reason})")
        return " ".join(bits)


Listener = Callable[[CacheEvent], None]


class EventBus:
    """Fan-out of :class:`CacheEvent` to registered listeners."""

    def __init__(self) -> None:
        self._listeners: List[Listener] = []
        self._lock = threading.Lock()

    def subscribe(self, listener: Listener) -> Callable[[], None]:
        """Register ``listener``; returns a callable that unsubscribes it."""
        if not callable(listener):
            raise TypeError("Event listener must be callable")
        with self._lock:
            self._listeners.append(listener)

        def unsubscribe() -> None:
            with self._lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)

        return unsubscribe

    def clear(self) -> None:
        with self._lock:
            self._listeners.clear()

    def emit(self, event: CacheEvent) -> None:
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(event.describe())
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception:
                logger.warning(
                    "cache event listener %r raised; continuing",
                    getattr(listener, "__name__", listener),
                    exc_info=True,
                )

    def __len__(self) -> int:
        with self._lock:
            return len(self._listeners)
