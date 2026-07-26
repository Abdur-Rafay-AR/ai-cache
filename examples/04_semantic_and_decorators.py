"""Semantic near-match caching, and caching whole pipelines with @cached.

Two capabilities that go beyond intercepting individual SDK calls.

1. Semantic matching serves a stored answer when a *different* prompt is close
   enough. "What is Python?" and "Can you explain Python?" hash differently but
   usually deserve the same answer. This is opt-in, because serving a stored
   answer for a merely similar prompt is a behavioral change you must consent
   to, and a threshold set too low turns your cache into a source of subtly
   wrong answers.

2. @cached caches at the function boundary rather than the SDK boundary, which
   also covers prompt construction and response parsing -- and works for
   providers with no interceptor at all.

    python examples/04_semantic_and_decorators.py
"""

import ai_cache


def semantic_demo() -> None:
    print("=== semantic matching ===")
    ai_cache.enable(
        backend="memory",
        semantic=True,
        # 0.95 is the strict default. Lower it only with evidence from your own
        # prompts -- and log event.similarity so you can audit what it matched.
        similarity_threshold=0.75,
    )
    engine = ai_cache.get_engine()

    engine.store(
        "openai",
        "gpt-4o",
        {"messages": [{"role": "user", "content": "how do I reverse a list in python"}]},
        {"answer": "Use list.reverse() or the [::-1] slice."},
    )

    result = engine.lookup(
        "openai",
        "gpt-4o",
        {"messages": [{"role": "user", "content": "how can I reverse a python list"}]},
    )
    print(f"  status     {result.status}")
    print(f"  similarity {result.similarity:.3f}" if result.similarity else "  no match")
    if result.entry:
        print(f"  answer     {result.entry.payload['data']['answer']}")

    # Unrelated prompts must still miss, or the threshold is too low.
    unrelated = engine.lookup(
        "openai",
        "gpt-4o",
        {"messages": [{"role": "user", "content": "what is the capital of France"}]},
    )
    print(f"  unrelated prompt -> {unrelated.status}")
    ai_cache.disable()


def decorator_demo() -> None:
    print("\n=== @cached over a whole pipeline ===")
    ai_cache.enable(backend="memory")

    work = []

    @ai_cache.cached(ttl="1h", tags=["summaries"])
    def summarize(document: str, style: str = "brief") -> dict:
        """Prompt building, the API call, and parsing are all cached together."""
        work.append(document)
        prompt = f"Summarize this {style}ly:\n\n{document}"
        return {"summary": f"[{style}] {document[:24]}...", "prompt_len": len(prompt)}

    print(" ", summarize("The quick brown fox jumps over the lazy dog."))
    print(" ", summarize("The quick brown fox jumps over the lazy dog."))
    print(f"  function body ran {len(work)} time(s) for 2 calls")

    # Argument order does not matter: the decorator binds through the signature.
    summarize(style="brief", document="The quick brown fox jumps over the lazy dog.")
    print(f"  still {len(work)} after a keyword-argument call")

    # Different arguments are genuinely different work.
    summarize("A completely different document.")
    print(f"  {len(work)} after a new document")

    print(f"  invalidated {ai_cache.invalidate(tag='summaries')} tagged entries")
    ai_cache.disable()


if __name__ == "__main__":
    semantic_demo()
    decorator_demo()
