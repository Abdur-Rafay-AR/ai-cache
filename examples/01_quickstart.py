"""Quickstart: caching with one line, and seeing what it saved.

Run it twice. The first run pays for the API call; the second returns from
disk in well under a millisecond and reports the saving.

    python examples/01_quickstart.py

Requires OPENAI_API_KEY. Swap in any provider -- the caching layer is the same.
"""

import os
import time

import ai_cache

# One line. Every OpenAI, Anthropic, and Gemini call in this process is now
# fingerprinted and cached; nothing below this point is cache-aware.
ai_cache.enable(ttl="24h")


def main() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY to run this example.")

    from openai import OpenAI

    client = OpenAI()
    prompt = "In one sentence: what is a cache?"

    for attempt in (1, 2):
        started = time.perf_counter()
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000

        print(f"\nCall {attempt}: {elapsed_ms:8.1f} ms")
        print(f"  {response.choices[0].message.content}")

    stats = ai_cache.get_stats()
    print(
        f"\n{stats['hits']} hit / {stats['misses']} miss"
        f"  |  {stats['tokens_saved']:,} tokens not re-generated"
        f"  |  ${stats['cost_saved_usd']:.6f} not spent"
    )
    print("\nInspect the cache from a shell:  ai-cache stats")


if __name__ == "__main__":
    main()
