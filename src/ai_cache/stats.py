"""Thread-safe statistics collection and reporting.

Tracks not just hit counts but what those hits were *worth*: tokens that were
not re-generated and dollars that were not spent, attributed per provider and
model. Latency is recorded as a reservoir of samples so percentiles are
available without storing every observation.
"""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, DefaultDict, Dict, List, Optional

from ._types import CacheStatus, Usage

__all__ = ["StatsCollector", "ProviderStats"]

_MAX_SAMPLES = 1024


@dataclass
class ProviderStats:
    """Counters for a single provider/model pair."""

    provider: str
    model: str
    hits: int = 0
    misses: int = 0
    semantic_hits: int = 0
    bypasses: int = 0
    errors: int = 0
    writes: int = 0
    tokens_saved: int = 0
    cost_saved_usd: float = 0.0

    @property
    def lookups(self) -> int:
        return self.hits + self.misses + self.semantic_hits

    @property
    def hit_rate(self) -> float:
        return (self.hits + self.semantic_hits) / self.lookups if self.lookups else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "hits": self.hits,
            "semantic_hits": self.semantic_hits,
            "misses": self.misses,
            "bypasses": self.bypasses,
            "errors": self.errors,
            "writes": self.writes,
            "hit_rate": round(self.hit_rate, 4),
            "tokens_saved": self.tokens_saved,
            "cost_saved_usd": round(self.cost_saved_usd, 6),
        }


class StatsCollector:
    """Aggregates cache activity for the lifetime of a process.

    All mutation happens under a lock; the counters are read from user threads
    (``get_stats()``) while interceptors write from request threads.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._by_model: DefaultDict[str, ProviderStats] = {}  # type: ignore[assignment]
        self._by_model = defaultdict(lambda: ProviderStats("", ""))
        self._hit_latency_ms: List[float] = []
        self._miss_latency_ms: List[float] = []
        self._evictions = 0
        self._unpriced_models: set = set()

    # ------------------------------------------------------------- recording

    def _bucket(self, provider: str, model: str) -> ProviderStats:
        identity = f"{provider}/{model}"
        bucket = self._by_model[identity]
        if not bucket.provider:
            bucket.provider, bucket.model = provider, model
        return bucket

    def record_lookup(
        self,
        provider: str,
        model: str,
        status: CacheStatus,
        *,
        latency_ms: Optional[float] = None,
        usage: Optional[Usage] = None,
        cost_usd: float = 0.0,
        priced: bool = True,
    ) -> None:
        """Record the outcome of one cache lookup."""
        with self._lock:
            bucket = self._bucket(provider, model)
            if status is CacheStatus.HIT:
                bucket.hits += 1
                bucket.tokens_saved += usage.known_total if usage else 0
                bucket.cost_saved_usd += cost_usd
            elif status is CacheStatus.SEMANTIC_HIT:
                bucket.semantic_hits += 1
                bucket.tokens_saved += usage.known_total if usage else 0
                bucket.cost_saved_usd += cost_usd
            elif status in (CacheStatus.MISS, CacheStatus.EXPIRED):
                bucket.misses += 1
            elif status is CacheStatus.BYPASS:
                bucket.bypasses += 1

            if not priced and model:
                self._unpriced_models.add(f"{provider}/{model}")

            if latency_ms is not None:
                target = (
                    self._hit_latency_ms
                    if status in (CacheStatus.HIT, CacheStatus.SEMANTIC_HIT)
                    else self._miss_latency_ms
                )
                target.append(latency_ms)
                if len(target) > _MAX_SAMPLES:
                    # Keep the most recent window rather than the first N, so
                    # the percentiles reflect current behavior.
                    del target[: len(target) - _MAX_SAMPLES]

    def record_write(self, provider: str, model: str) -> None:
        with self._lock:
            self._bucket(provider, model).writes += 1

    def record_error(self, provider: str, model: str) -> None:
        with self._lock:
            self._bucket(provider, model).errors += 1

    def record_evictions(self, count: int) -> None:
        with self._lock:
            self._evictions += count

    def reset(self) -> None:
        with self._lock:
            self._by_model.clear()
            self._hit_latency_ms.clear()
            self._miss_latency_ms.clear()
            self._evictions = 0
            self._unpriced_models.clear()
            self._started_at = time.time()

    # -------------------------------------------------------------- reporting

    @staticmethod
    def _percentile(samples: List[float], fraction: float) -> Optional[float]:
        if not samples:
            return None
        ordered = sorted(samples)
        index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
        return round(ordered[index], 3)

    def snapshot(self) -> Dict[str, Any]:
        """A JSON-serializable view of everything recorded so far."""
        with self._lock:
            buckets = [b for b in self._by_model.values() if b.lookups or b.writes]
            hits = sum(b.hits for b in buckets)
            semantic = sum(b.semantic_hits for b in buckets)
            misses = sum(b.misses for b in buckets)
            bypasses = sum(b.bypasses for b in buckets)
            lookups = hits + semantic + misses
            tokens = sum(b.tokens_saved for b in buckets)
            cost = sum(b.cost_saved_usd for b in buckets)
            hit_latency = list(self._hit_latency_ms)
            miss_latency = list(self._miss_latency_ms)
            by_model = [b.to_dict() for b in sorted(buckets, key=lambda x: -x.hits)]
            evictions = self._evictions
            unpriced = sorted(self._unpriced_models)
            uptime = time.time() - self._started_at

        latency_saved = 0.0
        if hit_latency and miss_latency:
            latency_saved = (
                (sum(miss_latency) / len(miss_latency) - sum(hit_latency) / len(hit_latency))
                * (hits + semantic)
                / 1000.0
            )

        return {
            "hits": hits,
            "semantic_hits": semantic,
            "misses": misses,
            "bypasses": bypasses,
            "lookups": lookups,
            "hit_rate": round((hits + semantic) / lookups, 4) if lookups else 0.0,
            "tokens_saved": tokens,
            "cost_saved_usd": round(cost, 6),
            "estimated_time_saved_seconds": round(max(0.0, latency_saved), 2),
            "evictions": evictions,
            "uptime_seconds": round(uptime, 1),
            "latency_ms": {
                "hit_p50": self._percentile(hit_latency, 0.50),
                "hit_p95": self._percentile(hit_latency, 0.95),
                "miss_p50": self._percentile(miss_latency, 0.50),
                "miss_p95": self._percentile(miss_latency, 0.95),
            },
            "by_model": by_model,
            "models_without_pricing": unpriced,
        }

    def to_prometheus(self, prefix: str = "ai_cache") -> str:
        """Render counters in Prometheus text exposition format.

        Lets a long-running service scrape cache effectiveness without pulling
        in a metrics dependency.
        """
        snap = self.snapshot()
        lines = [
            f"# HELP {prefix}_hits_total Cache hits served.",
            f"# TYPE {prefix}_hits_total counter",
            f"{prefix}_hits_total {snap['hits']}",
            f"# HELP {prefix}_misses_total Lookups that reached the provider.",
            f"# TYPE {prefix}_misses_total counter",
            f"{prefix}_misses_total {snap['misses']}",
            f"# HELP {prefix}_cost_saved_usd Estimated USD not spent due to hits.",
            f"# TYPE {prefix}_cost_saved_usd counter",
            f"{prefix}_cost_saved_usd {snap['cost_saved_usd']}",
            f"# HELP {prefix}_tokens_saved_total Tokens not regenerated.",
            f"# TYPE {prefix}_tokens_saved_total counter",
            f"{prefix}_tokens_saved_total {snap['tokens_saved']}",
            f"# HELP {prefix}_hit_ratio Share of lookups served from cache.",
            f"# TYPE {prefix}_hit_ratio gauge",
            f"{prefix}_hit_ratio {snap['hit_rate']}",
        ]
        for bucket in snap["by_model"]:
            labels = f'provider="{bucket["provider"]}",model="{bucket["model"]}"'
            lines.append(f"{prefix}_model_hits_total{{{labels}}} {bucket['hits']}")
            lines.append(f"{prefix}_model_misses_total{{{labels}}} {bucket['misses']}")
        return "\n".join(lines) + "\n"
