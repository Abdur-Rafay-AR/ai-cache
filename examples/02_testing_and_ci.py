"""Deterministic, offline tests over live LLM calls.

The problem: tests that call an LLM are slow, cost money, and fail randomly
because the model does not return the same text twice.

The pattern: record once, then replay forever. The recorded cache is committed
to the repository, and CI runs with `read_only=True` so a test that reaches a
prompt nobody recorded fails loudly instead of silently spending money.

    RECORD=1 pytest tests/     # once, with API keys, to record
    pytest tests/              # thereafter: offline, free, deterministic

    python examples/02_testing_and_ci.py
"""

import os
from pathlib import Path

import ai_cache

CASSETTE = Path(__file__).parent / "fixtures" / "llm-cassette"
RECORDING = os.environ.get("RECORD") == "1"


def configure_cache() -> None:
    """Wire the cache up for the current mode.

    In replay mode ``read_only`` guarantees the test suite cannot reach the
    network: an unrecorded prompt is a miss, the provider call fails without
    an API key, and the gap surfaces as a test failure rather than a charge.
    """
    ai_cache.enable(
        cache_dir=str(CASSETTE),
        read_only=not RECORDING,
        ttl=None,  # cassettes should not rot mid-run
        namespace="tests",
    )


def summarize(text: str) -> str:
    """The function under test -- ordinary code, unaware of any caching."""
    from openai import OpenAI

    response = OpenAI().chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": f"Summarize in five words: {text}"}],
        temperature=0,  # pin sampling so a re-record is reproducible too
    )
    return response.choices[0].message.content


def main() -> None:
    configure_cache()
    print("recording" if RECORDING else "replaying (offline, read-only)")

    misses_before = ai_cache.get_stats()["misses"]
    print(summarize("The cat sat on the mat while it rained outside."))

    if not RECORDING and ai_cache.get_stats()["misses"] > misses_before:
        raise SystemExit(
            "This prompt is not in the cassette. Re-record with RECORD=1."
        )

    stats = ai_cache.get_stats()
    print(f"hits={stats['hits']} misses={stats['misses']}")


if __name__ == "__main__":
    main()
