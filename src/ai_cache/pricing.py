"""Model pricing table and cost estimation.

A cache is only interesting if you can say what it saved. This module maps a
model identifier to a USD-per-million-token rate and turns token counts into
dollars.

Prices change and vary by region and contract, so the table is a *default*, not
a source of truth. Override it for your own rates::

    ai_cache.pricing.register("my-finetune-v3", input_usd=1.5, output_usd=6.0)

or point the library at a JSON file via ``AI_CACHE_PRICING_FILE``. Unknown
models yield a zero cost rather than a wrong one, and are reported separately in
statistics so the gap is visible instead of silently understating savings.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from ._types import Usage

__all__ = ["ModelPrice", "estimate_cost", "load_pricing_file", "lookup", "register"]


@dataclass(frozen=True)
class ModelPrice:
    """USD per one million tokens."""

    input_usd: float
    output_usd: float
    cached_input_usd: Optional[float] = None
    """Provider-side prompt-cache rate, when the provider offers one."""

    def cost(self, usage: Usage) -> float:
        prompt = usage.prompt_tokens or 0
        completion = usage.completion_tokens or 0
        if not prompt and not completion and usage.total_tokens:
            # Only a total was reported. Assume the common ~3:1 prompt:completion
            # split rather than dropping the datapoint entirely.
            prompt = int(usage.total_tokens * 0.75)
            completion = usage.total_tokens - prompt
        return (prompt * self.input_usd + completion * self.output_usd) / 1_000_000


# Rates in USD per million tokens. Keys are matched exactly first, then by
# longest registered prefix, so dated snapshots such as
# "gpt-4o-2024-11-20" inherit the "gpt-4o" entry automatically.
_PRICES: Dict[str, ModelPrice] = {
    # --- OpenAI ---
    "gpt-4o": ModelPrice(2.50, 10.00, cached_input_usd=1.25),
    "gpt-4o-mini": ModelPrice(0.15, 0.60, cached_input_usd=0.075),
    "gpt-4.1": ModelPrice(2.00, 8.00, cached_input_usd=0.50),
    "gpt-4.1-mini": ModelPrice(0.40, 1.60, cached_input_usd=0.10),
    "gpt-4.1-nano": ModelPrice(0.10, 0.40, cached_input_usd=0.025),
    "gpt-4-turbo": ModelPrice(10.00, 30.00),
    "gpt-4": ModelPrice(30.00, 60.00),
    "gpt-3.5-turbo": ModelPrice(0.50, 1.50),
    "o3": ModelPrice(2.00, 8.00),
    "o3-mini": ModelPrice(1.10, 4.40),
    "o4-mini": ModelPrice(1.10, 4.40),
    "text-embedding-3-small": ModelPrice(0.02, 0.0),
    "text-embedding-3-large": ModelPrice(0.13, 0.0),
    # --- Anthropic ---
    "claude-opus-4": ModelPrice(15.00, 75.00, cached_input_usd=1.50),
    "claude-sonnet-4": ModelPrice(3.00, 15.00, cached_input_usd=0.30),
    "claude-haiku-4": ModelPrice(1.00, 5.00, cached_input_usd=0.10),
    "claude-3-7-sonnet": ModelPrice(3.00, 15.00, cached_input_usd=0.30),
    "claude-3-5-sonnet": ModelPrice(3.00, 15.00, cached_input_usd=0.30),
    "claude-3-5-haiku": ModelPrice(0.80, 4.00, cached_input_usd=0.08),
    "claude-3-opus": ModelPrice(15.00, 75.00),
    "claude-3-sonnet": ModelPrice(3.00, 15.00),
    "claude-3-haiku": ModelPrice(0.25, 1.25),
    # --- Google ---
    "gemini-2.5-pro": ModelPrice(1.25, 10.00),
    "gemini-2.5-flash": ModelPrice(0.30, 2.50),
    "gemini-2.0-flash": ModelPrice(0.10, 0.40),
    "gemini-1.5-pro": ModelPrice(1.25, 5.00),
    "gemini-1.5-flash": ModelPrice(0.075, 0.30),
    # --- Mistral / Cohere / Groq-hosted open models ---
    "mistral-large": ModelPrice(2.00, 6.00),
    "mistral-small": ModelPrice(0.20, 0.60),
    "command-r-plus": ModelPrice(2.50, 10.00),
    "command-r": ModelPrice(0.15, 0.60),
    "llama-3.3-70b": ModelPrice(0.59, 0.79),
    "llama-3.1-8b": ModelPrice(0.05, 0.08),
}


def register(model: str, input_usd: float, output_usd: float, **kwargs: float) -> None:
    """Add or override a model's rate, in USD per million tokens."""
    if input_usd < 0 or output_usd < 0:
        raise ValueError("Prices must be non-negative")
    _PRICES[model.lower()] = ModelPrice(input_usd, output_usd, **kwargs)


def load_pricing_file(path: "str | Path") -> int:
    """Merge a JSON pricing file. Returns the number of models registered.

    Expected shape::

        {"gpt-4o": {"input_usd": 2.5, "output_usd": 10.0}, ...}
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for model, spec in data.items():
        register(
            model,
            input_usd=float(spec["input_usd"]),
            output_usd=float(spec["output_usd"]),
            **(
                {"cached_input_usd": float(spec["cached_input_usd"])}
                if "cached_input_usd" in spec
                else {}
            ),
        )
    return len(data)


def lookup(model: str) -> Optional[ModelPrice]:
    """Resolve a model id to a rate, falling back to longest-prefix match.

    Providers append dates and revisions to model ids
    (``claude-3-5-sonnet-20241022``, ``gpt-4o-2024-08-06``) and route through
    prefixes (``models/gemini-1.5-pro``, ``anthropic.claude-3-opus-v1``), so an
    exact-match-only table would go stale on every provider release.
    """
    if not model:
        return None
    needle = model.lower().strip()
    if needle in _PRICES:
        return _PRICES[needle]

    # Strip common routing prefixes applied by Bedrock/Vertex/OpenRouter.
    for separator in ("/", "."):
        if separator in needle:
            tail = needle.rsplit(separator, 1)[-1]
            if tail in _PRICES:
                return _PRICES[tail]

    best: Tuple[int, Optional[ModelPrice]] = (0, None)
    for known, price in _PRICES.items():
        if known in needle and len(known) > best[0]:
            best = (len(known), price)
    return best[1]


def estimate_cost(model: str, usage: Usage) -> float:
    """USD that a live call with this usage would have cost. 0.0 if unknown."""
    price = lookup(model)
    if price is None:
        return 0.0
    return price.cost(usage)


def is_known(model: str) -> bool:
    """Whether a rate exists, so callers can report coverage gaps honestly."""
    return lookup(model) is not None


def _load_env_pricing() -> None:
    """Load AI_CACHE_PRICING_FILE at import, if it is set and readable.

    A malformed file must not stop the library from importing -- but it also
    must not be silent, or the user sees their custom rates ignored with no
    explanation and concludes the feature is broken.
    """
    path = os.environ.get("AI_CACHE_PRICING_FILE")
    if not path:
        return
    if not Path(path).is_file():
        warnings.warn(
            f"AI_CACHE_PRICING_FILE points at {path!r}, which does not exist; "
            "using built-in rates.",
            RuntimeWarning,
            stacklevel=2,
        )
        return
    try:
        load_pricing_file(path)
    except Exception as exc:  # pragma: no cover - depends on a user-supplied file
        warnings.warn(
            f"Could not load pricing from {path!r} ({exc}); using built-in rates.",
            RuntimeWarning,
            stacklevel=2,
        )


_load_env_pricing()
