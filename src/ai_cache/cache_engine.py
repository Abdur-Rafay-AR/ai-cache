"""Deprecated compatibility shim for ``ai_cache.cache_engine``.

Version 0.1 exposed ``CacheEngine`` from this module. It now lives in
:mod:`ai_cache.engine` with a different constructor -- it takes a
:class:`~ai_cache.config.CacheConfig` rather than loose ``cache_dir`` and
``ttl`` arguments, and its ``get``/``set`` methods were replaced by
``lookup``/``store``.

Importing from here still works and emits a :class:`DeprecationWarning`. The
old keyword arguments are translated so existing code keeps running, but the
old *method* names are not reimplemented: they had incompatible semantics
(``get`` returned a bare payload, ``lookup`` returns a
:class:`~ai_cache._types.LookupResult` carrying the reason for a miss), and
silently changing what a call returns is worse than a clear failure.

This module will be removed in 1.0.
"""

from __future__ import annotations

import warnings
from typing import Any, Optional

from .config import CacheConfig
from .engine import CacheEngine as _CacheEngine

__all__ = ["CacheEngine"]


class CacheEngine(_CacheEngine):
    """Deprecated. Use :class:`ai_cache.engine.CacheEngine` with a config."""

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        ttl: Optional[int] = None,
        config: Optional[CacheConfig] = None,
        **kwargs: Any,
    ) -> None:
        warnings.warn(
            "ai_cache.cache_engine.CacheEngine is deprecated and will be removed in "
            "1.0. Use ai_cache.CacheEngine(CacheConfig(...)), or simply "
            "ai_cache.enable().",
            DeprecationWarning,
            stacklevel=2,
        )
        if config is None:
            config = CacheConfig(
                **{
                    k: v
                    for k, v in {"cache_dir": cache_dir, "ttl": ttl, **kwargs}.items()
                    if v is not None
                }
            )
        super().__init__(config)
