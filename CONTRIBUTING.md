# Contributing to ai-cache

Thanks for considering a contribution. This document covers how to get set up, what the code is shaped like, and what a reviewable change looks like.

## Getting set up

```bash
git clone https://github.com/Abdur-Rafay-AR/ai-cache.git
cd ai-cache
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

The whole suite runs in a few seconds with no network access and no API keys. If it does not, that is a bug worth reporting on its own.

```bash
pytest                          # everything
pytest tests/test_keys.py -v    # one module
pytest --cov=ai_cache --cov-report=term-missing
ruff check src tests          # lint
ruff format src tests         # format
mypy
```

`ruff` handles both linting and formatting, so there is no second formatter to disagree with it.

## The shape of the codebase

The central design decision is that **cache policy knows nothing about providers, and provider integration knows nothing about storage.** That separation is why the entire policy surface can be tested without importing a single provider SDK.

```
src/ai_cache/
├── keys.py            Request canonicalization and key derivation
├── engine.py          Policy: lookup, store, TTL, eviction, accounting
├── serialization.py   Provider responses <-> storable envelopes
├── config.py          Validated configuration, env loading
├── pricing.py         Model rate table and cost estimation
├── stats.py           Thread-safe counters, Prometheus export
├── semantic.py        Optional embedding-similarity matching
├── observability.py   Logger and the event bus
├── cli.py             The ai-cache command
├── backends/          Storage: memory, sqlite, redis, tiered, null
└── interceptors/      SDK patching: openai, anthropic, gemini
```

Read them in that order; each layer only depends on the ones above it.

### Where to be careful

**`keys.py` is the highest-risk file in the project.** A bug there does not crash - it serves a wrong answer confidently, which is the worst failure mode a cache has. Two rules:

- Two requests that would produce interchangeable responses must hash the same.
- Two that would not must never collide.

When in doubt, prefer a false miss (slower, correct) over a false hit (fast, wrong). If you change how keys are derived in a way that would make existing entries wrong, bump `KeyBuilder.version` so old entries are invalidated instead of misread.

**`interceptors/` patches other people's internals.** SDK layouts move between releases. Resolve attribute paths defensively (see `_resolve`), accept several candidate paths, and never let a patch failure be silent - a missing SDK is a debug-level skip, but an SDK that is present and unexpectedly shaped is a warning, because it means caching is quietly not happening.

**Every cache failure must degrade to a miss.** A corrupt entry, a full disk, an unreachable Redis, an unkeyable request - all of them fall through to the real provider call and log. A cache added to make an application faster must never be able to take it down. If you add a code path that can raise into a caller's LLM call, it needs a very good reason.

## Adding a provider

Providers are pluggable; you do not need to modify the package to add one.

```python
from ai_cache.interceptors import BaseInterceptor, register_interceptor

class CohereInterceptor(BaseInterceptor):
    provider = "cohere"
    module_name = "cohere"

    def install(self) -> bool:
        import cohere
        return self.patches.apply(
            cohere.Client, "chat", self.wrap_sync(cohere.Client.chat)
        )

    def extract_model(self, args, kwargs, instance=None) -> str:
        return kwargs.get("model", "unknown")

register_interceptor(CohereInterceptor)
```

To contribute one into the package:

1. Add the module under `src/ai_cache/interceptors/`.
2. Patch the **class** where the SDK defines the method, not an instance attribute - that covers clients built before `enable()` and clients built inside other libraries.
3. Cover sync, async, and streaming variants if the SDK has them.
4. Add a fake SDK to `tests/conftest.py` that **mirrors the real module layout**. This matters: a fake with a convenient shape lets a broken interceptor pass its tests, which is exactly how the v0.1 bugs survived two releases.
5. Add pricing entries to `pricing.py` if the models are not covered.

## Adding a backend

Subclass `CacheBackend` and implement the abstract methods. Then add its name to the `backend` fixture in `tests/test_backends.py` - the conformance suite is parametrized, so your backend proves it honors the contract rather than merely compiling.

Backends must be safe to call from multiple threads, and must not apply TTL themselves beyond reporting `expires_at` (expiry is the engine's decision, so `serve_stale_on_error` stays possible).

## Pull requests

- **One concern per PR.** A bug fix and a refactor in the same diff are hard to review and harder to revert.
- **Tests are expected**, especially for anything touching keys, serialization, or interception. A test that fails before your change and passes after is the most useful thing in the diff.
- **Explain the "why" in the commit message**, not the "what" - the diff already says what changed. If you fixed a bug, say what the wrong behavior was and what it caused.
- **Do not bump the version.** Maintainers handle releases.
- Run `ruff check src tests`, `ruff format src tests`, and `pytest` before pushing. CI runs all three plus a job against the real provider SDKs.

## Reporting bugs

The most useful report includes:

- Output of `ai-cache config` and `ai-cache stats`.
- Your Python version and provider SDK versions (`pip show openai anthropic`).
- A minimal reproduction.

For "caching does not seem to work", these two are usually decisive:

```python
ai_cache.enable(verbose=True)     # logs every cache decision
print(ai_cache.active_providers())  # empty means nothing was patched
```

and for "these two calls should have shared an entry":

```console
$ ai-cache explain request-a.json
$ ai-cache explain request-b.json
```

Comparing the normalized parameter lists usually shows the culprit immediately.

## Security

Do not open a public issue for a security problem. See [SECURITY.md](SECURITY.md).

## Code of conduct

Be decent to each other. See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## License

Contributions are licensed under the MIT License, the same as the project.
