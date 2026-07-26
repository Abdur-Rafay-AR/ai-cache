"""Configuration object, environment loading, and validation."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

from .errors import ConfigurationError

__all__ = ["CacheConfig", "EvictionPolicy", "DEFAULT_CACHE_DIR"]

DEFAULT_CACHE_DIR = Path.home() / ".ai-cache"

_TRUTHY = {"1", "true", "yes", "on", "y"}
_FALSY = {"0", "false", "no", "off", "n"}

#: Valid values for :attr:`CacheConfig.eviction`.
EvictionPolicy = str
_EVICTION_POLICIES: Set[str] = {"lru", "lfu", "fifo", "none"}
_BACKENDS: Set[str] = {"sqlite", "memory", "redis", "tiered", "null"}


def _env_bool(name: str, default: Optional[bool] = None) -> Optional[bool]:
    raw = os.environ.get(name)
    if raw is None:
        return default
    lowered = raw.strip().lower()
    if lowered in _TRUTHY:
        return True
    if lowered in _FALSY:
        return False
    raise ConfigurationError(f"{name} must be a boolean-ish value, got {raw!r}")


def _env_int(name: str, default: Optional[int] = None) -> Optional[int]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: Optional[float] = None) -> Optional[float]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number, got {raw!r}") from exc


def _parse_size(value: "str | int | None") -> Optional[int]:
    """Accept ``"500MB"``, ``"2 GiB"``, or a raw byte count."""
    if value is None:
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip().lower().replace(" ", "")
    if not text:
        return None
    units = {
        "b": 1,
        "kb": 1000,
        "mb": 1000**2,
        "gb": 1000**3,
        "tb": 1000**4,
        "kib": 1024,
        "mib": 1024**2,
        "gib": 1024**3,
        "tib": 1024**4,
    }
    for suffix in sorted(units, key=len, reverse=True):
        if text.endswith(suffix):
            number = text[: -len(suffix)]
            try:
                return int(float(number) * units[suffix])
            except ValueError as exc:
                raise ConfigurationError(f"Cannot parse size {value!r}") from exc
    try:
        return int(float(text))
    except ValueError as exc:
        raise ConfigurationError(f"Cannot parse size {value!r}") from exc


def _parse_duration(value: "str | int | float | None") -> Optional[float]:
    """Accept ``"30s"``, ``"15m"``, ``"7d"``, or a raw number of seconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().lower().replace(" ", "")
    if not text:
        return None
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}
    if text[-1] in units:
        try:
            return float(text[:-1]) * units[text[-1]]
        except ValueError as exc:
            raise ConfigurationError(f"Cannot parse duration {value!r}") from exc
    try:
        return float(text)
    except ValueError as exc:
        raise ConfigurationError(f"Cannot parse duration {value!r}") from exc


@dataclass
class CacheConfig:
    """Every knob the cache exposes, in one validated object.

    Construct it directly for full control, or let :func:`ai_cache.enable`
    build one from keyword arguments. Values not passed explicitly fall back to
    ``AI_CACHE_*`` environment variables, which makes it possible to turn
    caching on for a CI job or a laptop without touching application code.
    """

    # --- storage ---
    backend: str = "sqlite"
    cache_dir: Path = field(default_factory=lambda: DEFAULT_CACHE_DIR)
    redis_url: Optional[str] = None
    namespace: str = "default"

    # --- lifetime and capacity ---
    ttl: Optional[float] = None
    max_entries: Optional[int] = None
    max_size_bytes: Optional[int] = None
    eviction: EvictionPolicy = "lru"
    memory_entries: int = 512
    """Size of the in-process tier when ``backend="tiered"``."""

    # --- behavior ---
    enabled: bool = True
    read_only: bool = False
    """Serve hits but never write. Useful for reproducible replay in CI."""
    write_only: bool = False
    """Populate the cache without serving from it. Useful for warming."""
    cache_non_deterministic: bool = True
    """Cache requests with sampling enabled. Disable for strict correctness."""
    cache_errors: bool = False
    """Cache provider exceptions as negative entries."""
    serve_stale_on_error: bool = False
    """On upstream failure, return an expired entry rather than raising."""
    max_payload_bytes: Optional[int] = 8 * 1024 * 1024
    """Skip caching responses larger than this, to protect the store."""
    cache_streaming: bool = True
    """Record streamed chunks and replay them on hit."""

    # --- keying ---
    ignore_params: Set[str] = field(default_factory=set)
    include_only_params: Optional[Set[str]] = None
    key_version: int = 2

    # --- semantic matching ---
    semantic: bool = False
    similarity_threshold: float = 0.95
    embedding_model: str = "text-embedding-3-small"
    semantic_candidates: int = 200

    # --- providers ---
    providers: Optional[Sequence[str]] = None
    """Restrict interception to these providers. ``None`` means all available."""

    # --- observability ---
    verbose: bool = False
    log_level: Optional[str] = None
    collect_prompt_excerpts: bool = True
    """Store a short plaintext excerpt per entry for ``ai-cache inspect``.
    Turn off when prompts are sensitive and the store is shared."""

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir).expanduser()
        self.ttl = _parse_duration(self.ttl)
        self.max_size_bytes = _parse_size(self.max_size_bytes)
        self.max_payload_bytes = _parse_size(self.max_payload_bytes)
        self.ignore_params = set(self.ignore_params or ())
        if self.include_only_params is not None:
            self.include_only_params = set(self.include_only_params)
        self.validate()

    def validate(self) -> "CacheConfig":
        """Fail loudly on contradictory settings rather than misbehaving later."""
        if self.backend not in _BACKENDS:
            raise ConfigurationError(
                f"Unknown backend {self.backend!r}; expected one of {sorted(_BACKENDS)}"
            )
        if self.eviction not in _EVICTION_POLICIES:
            raise ConfigurationError(
                f"Unknown eviction policy {self.eviction!r}; "
                f"expected one of {sorted(_EVICTION_POLICIES)}"
            )
        if self.backend == "redis" and not self.redis_url:
            raise ConfigurationError("backend='redis' requires redis_url")
        if self.read_only and self.write_only:
            raise ConfigurationError("read_only and write_only are mutually exclusive")
        if self.ttl is not None and self.ttl <= 0:
            raise ConfigurationError("ttl must be positive; use None for no expiry")
        if self.max_entries is not None and self.max_entries <= 0:
            raise ConfigurationError("max_entries must be positive")
        if self.max_size_bytes is not None and self.max_size_bytes <= 0:
            raise ConfigurationError("max_size_bytes must be positive")
        if not 0.0 < self.similarity_threshold <= 1.0:
            raise ConfigurationError("similarity_threshold must be in (0.0, 1.0]")
        if self.memory_entries < 0:
            raise ConfigurationError("memory_entries must be non-negative")
        if self.providers is not None:
            self.providers = tuple(p.lower() for p in self.providers)
        if self.include_only_params is not None and self.ignore_params:
            raise ConfigurationError(
                "include_only_params and ignore_params cannot both be set; "
                "include_only_params already excludes everything else"
            )
        return self

    def evolve(self, **changes: Any) -> "CacheConfig":
        """Return a validated copy with ``changes`` applied."""
        return replace(self, **changes)

    @property
    def db_path(self) -> Path:
        return self.cache_dir / "cache.db"

    @classmethod
    def from_env(cls, **overrides: Any) -> "CacheConfig":
        """Build a config from ``AI_CACHE_*`` variables, then apply overrides.

        Explicit keyword arguments always win over the environment, so a call
        site that hard-codes a setting is never silently overridden by a
        stray shell variable.
        """
        env: Dict[str, Any] = {}

        def maybe(key: str, value: Any) -> None:
            if value is not None:
                env[key] = value

        maybe("backend", os.environ.get("AI_CACHE_BACKEND"))
        maybe("cache_dir", os.environ.get("AI_CACHE_DIR"))
        maybe("redis_url", os.environ.get("AI_CACHE_REDIS_URL"))
        maybe("namespace", os.environ.get("AI_CACHE_NAMESPACE"))
        maybe("ttl", os.environ.get("AI_CACHE_TTL"))
        maybe("max_entries", _env_int("AI_CACHE_MAX_ENTRIES"))
        maybe("max_size_bytes", os.environ.get("AI_CACHE_MAX_SIZE"))
        maybe("eviction", os.environ.get("AI_CACHE_EVICTION"))
        maybe("enabled", _env_bool("AI_CACHE_ENABLED"))
        maybe("read_only", _env_bool("AI_CACHE_READ_ONLY"))
        maybe("write_only", _env_bool("AI_CACHE_WRITE_ONLY"))
        maybe("cache_errors", _env_bool("AI_CACHE_CACHE_ERRORS"))
        maybe("cache_streaming", _env_bool("AI_CACHE_STREAMING"))
        maybe("serve_stale_on_error", _env_bool("AI_CACHE_SERVE_STALE"))
        maybe("semantic", _env_bool("AI_CACHE_SEMANTIC"))
        maybe("similarity_threshold", _env_float("AI_CACHE_SIMILARITY"))
        maybe("embedding_model", os.environ.get("AI_CACHE_EMBEDDING_MODEL"))
        maybe("verbose", _env_bool("AI_CACHE_VERBOSE"))
        maybe("log_level", os.environ.get("AI_CACHE_LOG_LEVEL"))
        maybe("collect_prompt_excerpts", _env_bool("AI_CACHE_PROMPT_EXCERPTS"))

        raw_providers = os.environ.get("AI_CACHE_PROVIDERS")
        if raw_providers:
            env["providers"] = tuple(
                p.strip().lower() for p in raw_providers.split(",") if p.strip()
            )

        raw_ignore = os.environ.get("AI_CACHE_IGNORE_PARAMS")
        if raw_ignore:
            env["ignore_params"] = {p.strip() for p in raw_ignore.split(",") if p.strip()}

        env.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**env)

    def describe(self) -> Dict[str, Any]:
        """A JSON-safe summary for ``ai-cache config`` and bug reports."""
        return {
            "backend": self.backend,
            "cache_dir": str(self.cache_dir),
            "namespace": self.namespace,
            "ttl": self.ttl,
            "max_entries": self.max_entries,
            "max_size_bytes": self.max_size_bytes,
            "eviction": self.eviction,
            "read_only": self.read_only,
            "write_only": self.write_only,
            "cache_non_deterministic": self.cache_non_deterministic,
            "cache_errors": self.cache_errors,
            "cache_streaming": self.cache_streaming,
            "serve_stale_on_error": self.serve_stale_on_error,
            "semantic": self.semantic,
            "similarity_threshold": self.similarity_threshold,
            "providers": list(self.providers) if self.providers else None,
            "ignore_params": sorted(self.ignore_params),
            "key_version": self.key_version,
        }
