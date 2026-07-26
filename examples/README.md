# Examples

Each file is runnable on its own and covers a distinct real use case.

| File | What it shows | Needs an API key |
|---|---|---|
| [`01_quickstart.py`](01_quickstart.py) | Caching in one line; measuring the latency and cost difference | Yes |
| [`02_testing_and_ci.py`](02_testing_and_ci.py) | Recording a cassette so tests run offline, free, and deterministically | To record only |
| [`03_production.py`](03_production.py) | Shared tiered cache, bounded storage, metrics hooks, prompt versioning | Optional |
| [`04_semantic_and_decorators.py`](04_semantic_and_decorators.py) | Near-match caching and `@cached` over a whole pipeline | No |

Start with `04`, which runs with no credentials at all:

```bash
python examples/04_semantic_and_decorators.py
```

Then, with `OPENAI_API_KEY` set:

```bash
python examples/01_quickstart.py    # run it twice
ai-cache stats
```

## The pattern each one demonstrates

**`01` - the pitch.** Enable, make the same call twice, and watch the second one return in microseconds for free.

**`02` - the highest-value use case for most teams.** LLM calls in a test suite are slow, cost money, and fail randomly because the model does not return the same text twice. Record once, commit the cassette, and run CI with `read_only=True` so an unrecorded prompt fails loudly instead of silently spending money.

**`03` - what changes once more than one process is involved.** A shared Redis store with an in-process tier in front of it, a size cap with LRU eviction, a TTL, namespacing by prompt version so a new template does not serve the old one's answers, and a bypass wired to a user's "regenerate" button.

**`04` - the two features that go beyond intercepting SDK calls.** Semantic matching for prompts that differ in wording but not in meaning, and `@cached` for caching whole pipelines including prompt construction and parsing.
