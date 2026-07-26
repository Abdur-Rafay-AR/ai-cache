"""Shared value objects used across backends, interceptors, and the engine."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

__all__ = ["CacheEntry", "CacheStatus", "LookupResult", "Usage"]


class CacheStatus(str, Enum):
    """Outcome of a cache lookup, surfaced on responses and to event hooks."""

    HIT = "hit"
    """An exact fingerprint match was served from storage."""

    SEMANTIC_HIT = "semantic_hit"
    """A different prompt matched above the semantic-similarity threshold."""

    MISS = "miss"
    """Nothing usable was stored; the upstream provider was called."""

    EXPIRED = "expired"
    """An entry existed but was past its TTL and was evicted on read."""

    BYPASS = "bypass"
    """Caching was deliberately skipped (non-deterministic request, ``no_cache``, ...)."""

    STALE = "stale"
    """An expired entry was served anyway because ``serve_stale_on_error`` applied."""

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


@dataclass(frozen=True)
class Usage:
    """Token accounting extracted from a provider response.

    Fields are optional because providers disagree on what they report; a
    ``None`` means "not reported", which is distinct from a reported zero.
    """

    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None

    @property
    def known_total(self) -> int:
        """Best-effort total, deriving the sum when only components are known."""
        if self.total_tokens is not None:
            return self.total_tokens
        parts = [t for t in (self.prompt_tokens, self.completion_tokens) if t is not None]
        return sum(parts)

    def to_dict(self) -> Dict[str, Optional[int]]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "Usage":
        if not data:
            return cls()
        return cls(
            prompt_tokens=data.get("prompt_tokens"),
            completion_tokens=data.get("completion_tokens"),
            total_tokens=data.get("total_tokens"),
        )


@dataclass
class CacheEntry:
    """A single stored response plus the metadata needed to manage it.

    ``payload`` is always a JSON-serializable structure. Provider-specific
    reconstruction into SDK objects happens at the interceptor boundary, so the
    stored form stays portable between backends and library versions.
    """

    key: str
    provider: str
    model: str
    payload: Any
    created_at: float = field(default_factory=time.time)
    accessed_at: float = field(default_factory=time.time)
    hits: int = 0
    expires_at: Optional[float] = None
    namespace: str = "default"
    tags: List[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    size_bytes: int = 0
    embedding: Optional[List[float]] = None
    prompt_digest: Optional[str] = None
    """Human-readable excerpt of the request, for ``ai-cache inspect``."""

    def is_expired(self, now: Optional[float] = None) -> bool:
        if self.expires_at is None:
            return False
        return (now if now is not None else time.time()) >= self.expires_at

    def age(self, now: Optional[float] = None) -> float:
        return (now if now is not None else time.time()) - self.created_at

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "provider": self.provider,
            "model": self.model,
            "payload": self.payload,
            "created_at": self.created_at,
            "accessed_at": self.accessed_at,
            "hits": self.hits,
            "expires_at": self.expires_at,
            "namespace": self.namespace,
            "tags": list(self.tags),
            "usage": self.usage.to_dict(),
            "cost_usd": self.cost_usd,
            "size_bytes": self.size_bytes,
            "prompt_digest": self.prompt_digest,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CacheEntry":
        return cls(
            key=data["key"],
            provider=data.get("provider", "unknown"),
            model=data.get("model", "unknown"),
            payload=data.get("payload"),
            created_at=data.get("created_at", time.time()),
            accessed_at=data.get("accessed_at", time.time()),
            hits=data.get("hits", 0),
            expires_at=data.get("expires_at"),
            namespace=data.get("namespace", "default"),
            tags=list(data.get("tags") or []),
            usage=Usage.from_dict(data.get("usage")),
            cost_usd=data.get("cost_usd", 0.0),
            size_bytes=data.get("size_bytes", 0),
            embedding=data.get("embedding"),
            prompt_digest=data.get("prompt_digest"),
        )


@dataclass
class LookupResult:
    """What a lookup produced, including *why* when nothing was served."""

    status: CacheStatus
    entry: Optional[CacheEntry] = None
    similarity: Optional[float] = None
    reason: Optional[str] = None

    def __bool__(self) -> bool:
        """True when a usable entry is present."""
        return self.entry is not None and self.status in (
            CacheStatus.HIT,
            CacheStatus.SEMANTIC_HIT,
            CacheStatus.STALE,
        )
