"""Optional near-match caching via embedding similarity.

Exact fingerprinting misses the most common real-world repeat: the same
question asked with different words. "What is Python?" and "Can you explain
Python?" hash differently but usually deserve the same answer.

Semantic caching trades strictness for reach. It is **off by default** because
serving a stored answer for a merely-similar prompt is a behavioral change a
user must opt into, and because a threshold set too low turns a cache into a
source of subtly wrong answers.

Guardrails enforced here:

* Candidates are limited to the same provider *and* model.
* Similarity must meet the configured threshold (default 0.95, deliberately
  strict).
* The similarity score is reported on every semantic hit, so callers can log or
  reject it.

Embeddings come from a user-supplied callable, so this module has no hard
dependency on any embedding provider. Pass ``embedder=`` to
:func:`ai_cache.enable`, or install ``ai-cache[semantic]`` for the built-in
local sentence-transformers embedder.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

from ._types import CacheEntry
from .errors import ConfigurationError
from .observability import logger

__all__ = ["SemanticIndex", "cosine_similarity", "Embedder", "hashing_embedder"]

Embedder = Callable[[str], Sequence[float]]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in pure Python, clamped to ``[-1, 1]``.

    NumPy would be faster, but adding it as a hard dependency for a library
    whose selling point is "zero dependencies" is a bad trade. When the vectors
    are pre-normalized this reduces to a dot product anyway, and the candidate
    set is bounded by ``semantic_candidates``.
    """
    if len(a) != len(b) or not a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / math.sqrt(norm_a * norm_b)))


_TOKEN_RE = re.compile(r"[a-z0-9']+")


def _stable_bucket(token: str) -> int:
    """Map a token to a bucket identically in every process, forever.

    Python randomizes ``hash()`` for strings per interpreter run (PYTHONHASHSEED),
    so using it here would give the same prompt a different vector after a
    restart. Embeddings persisted in SQLite would then never match the query
    vectors of a later process -- semantic caching would appear to work in a
    single session and silently stop working across runs. blake2b is stable
    across processes, platforms, and releases.
    """
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big")


def hashing_embedder(dimensions: int = 512) -> Embedder:
    """A dependency-free bag-of-words embedder using the hashing trick.

    This is a genuine fallback, not a toy: hashed token counts with sublinear
    scaling recover most near-duplicate and paraphrase-with-shared-vocabulary
    matches, which is the bulk of what a prompt cache sees. It cannot capture
    synonymy ("car" vs "automobile") -- for that, supply a real embedding model.
    Because it is deterministic and local, it costs nothing per lookup and
    leaks no prompt text to a third party.
    """

    def embed(text: str) -> List[float]:
        vector = [0.0] * dimensions
        tokens = _TOKEN_RE.findall(text.lower())
        for token in tokens:
            vector[_stable_bucket(token) % dimensions] += 1.0
        # Sublinear scaling keeps a repeated word from dominating the vector.
        vector = [math.log1p(v) for v in vector]
        norm = math.sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector] if norm else vector

    return embed


def openai_embedder(model: str = "text-embedding-3-small", client: Any = None) -> Embedder:
    """Build an embedder backed by OpenAI's embeddings endpoint.

    Note the cost model: every cache *miss* pays for one embedding call. That is
    typically 100-1000x cheaper than the completion it might save, but it is not
    free, and it means a cache with a very low hit rate can cost more than it
    saves. Prefer :func:`hashing_embedder` or a local model for high-volume,
    low-hit-rate workloads.
    """

    def embed(text: str) -> List[float]:
        nonlocal client
        if client is None:
            try:
                import openai  # type: ignore[import-not-found]
            except ImportError as exc:  # pragma: no cover
                raise ConfigurationError(
                    "openai_embedder requires the 'openai' package"
                ) from exc
            client = openai.OpenAI()
        response = client.embeddings.create(model=model, input=text)
        return list(response.data[0].embedding)

    return embed


class SemanticIndex:
    """Finds the nearest stored entry for a prompt, above a threshold."""

    def __init__(
        self,
        embedder: Embedder,
        threshold: float = 0.95,
        max_candidates: int = 200,
    ) -> None:
        if not callable(embedder):
            raise ConfigurationError("embedder must be callable")
        if not 0.0 < threshold <= 1.0:
            raise ConfigurationError("threshold must be in (0.0, 1.0]")
        self._embedder = embedder
        self.threshold = threshold
        self.max_candidates = max_candidates
        self._lock = threading.Lock()
        self._cache: dict = {}
        self._failures = 0

    def embed(self, text: str) -> Optional[List[float]]:
        """Embed ``text``, memoizing within the process and never raising.

        An embedding provider outage must degrade the cache to exact-match
        behavior, not break the application's LLM calls.
        """
        if not text:
            return None
        with self._lock:
            cached = self._cache.get(text)
        if cached is not None:
            return cached
        try:
            vector = [float(v) for v in self._embedder(text)]
        except Exception as exc:
            self._failures += 1
            if self._failures <= 3:
                logger.warning("Embedding failed (%s); falling back to exact matching", exc)
            return None
        with self._lock:
            if len(self._cache) > 2048:
                self._cache.clear()
            self._cache[text] = vector
        return vector

    def search(
        self, query_vector: Sequence[float], candidates: Iterable[CacheEntry]
    ) -> Optional[Tuple[CacheEntry, float]]:
        """Return the best ``(entry, similarity)`` at or above the threshold."""
        best: Optional[Tuple[CacheEntry, float]] = None
        examined = 0
        for entry in candidates:
            if entry.embedding is None:
                continue
            examined += 1
            if examined > self.max_candidates:
                break
            score = cosine_similarity(query_vector, entry.embedding)
            if score >= self.threshold and (best is None or score > best[1]):
                best = (entry, score)
                if score >= 0.999:
                    # Effectively identical text; no closer match exists.
                    break
        return best

    @staticmethod
    def text_for(request: dict) -> str:
        """Flatten a request into the text to embed.

        The whole conversation matters, not just the last turn: a follow-up
        like "and in French?" means something different after a different
        preceding message.
        """
        parts: List[str] = []
        system = request.get("system")
        if isinstance(system, str):
            parts.append(system)

        messages = request.get("messages") or request.get("contents") or []
        if isinstance(messages, str):
            parts.append(messages)
        elif isinstance(messages, Sequence):
            for message in messages:
                if isinstance(message, str):
                    parts.append(message)
                    continue
                if not isinstance(message, dict):
                    continue
                role = message.get("role", "")
                content = message.get("content") or message.get("parts")
                if isinstance(content, str):
                    parts.append(f"{role}: {content}")
                elif isinstance(content, Sequence):
                    for part in content:
                        if isinstance(part, str):
                            parts.append(f"{role}: {part}")
                        elif isinstance(part, dict) and isinstance(part.get("text"), str):
                            parts.append(f"{role}: {part['text']}")

        for key in ("prompt", "input", "query"):
            value = request.get(key)
            if isinstance(value, str):
                parts.append(value)

        return "\n".join(p for p in parts if p).strip()
