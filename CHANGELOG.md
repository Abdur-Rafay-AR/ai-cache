# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-07-26

A rewrite. The public API is broadly compatible, but caching for two of the three supported providers did not work at all before this release, so upgrading changes behavior substantially.

### Fixed

- **Anthropic caching never worked.** The interceptor read `anthropic.Anthropic.messages.create`. That attribute does not exist - `messages` is built per client instance in `__init__`, not defined on the class - and the resulting `AttributeError` was swallowed by a bare `except`. Anthropic calls were never cached, and nothing reported it.
- **Gemini caching never hit.** Requests were keyed off `str(content)` and `str(generation_config)`. SDK `repr` output commonly embeds memory addresses, which never repeat, so every call produced a new key.
- **OpenAI caching missed most clients.** Instance attributes were patched from inside a patched `__init__`, and `self._patch_client_methods(self)` called an interceptor method on the client object. Clients constructed before `enable()`, or inside libraries such as LangChain, were never covered.
- **`disable()` did not restore the modern OpenAI API.** It explicitly gave up, leaving the SDK patched for the rest of the process.
- **Cached responses were structurally broken.** Reconstruction used `type("CachedResponse", (), cached_dict)()`, which builds a class whose attributes are dict keys. Nested data stayed as plain dicts, `response["choices"]` raised `TypeError`, and `isinstance` checks failed - so downstream code broke precisely on a cache hit.
- **Identical requests missed on transport noise.** `timeout`, `extra_headers`, `user`, request IDs, and callbacks all fed the key.
- A fresh SQLite connection was opened on every single cache operation.

### Added

- **Streaming support.** Streamed responses are recorded chunk by chunk and replayed on a hit. Chunks pass through the instant they arrive, so time-to-first-token is unchanged, and an interrupted stream is never stored as if it were complete.
- **Async support** for every provider.
- **Pluggable backends:** `sqlite` (default), `memory`, `redis`, `tiered` (in-process tier over a durable store), and `null`.
- **Eviction and capacity limits:** `max_entries`, `max_size_bytes` (accepts `"500MB"`), with `lru`, `lfu`, `fifo`, or `none`.
- **Cost accounting.** A built-in pricing table for current OpenAI, Anthropic, Google, Mistral, Cohere, and Llama models, with longest-prefix resolution so dated snapshots inherit their base rate. Statistics report tokens and dollars saved. Rates are overridable via `pricing.register()` or `AI_CACHE_PRICING_FILE`.
- **The `ai-cache` CLI:** `stats`, `ls`, `show`, `explain`, `clear`, `prune`, `invalidate`, `export`, `import`, `config`.
- **Namespaces and tags** for partitioning and targeted invalidation.
- **Scope context managers:** `bypass()`, `refresh()`, and `scope()`, all thread-local.
- **`@cached` decorator** for caching functions, chains, and pipelines, including `async def`.
- **Optional semantic matching** on embedding similarity, off by default, restricted to the same provider and model, with the similarity score reported on every hit.
- **Observability:** an `ai_cache` logger, an event bus (`on_event`), and Prometheus export.
- **Configuration via `AI_CACHE_*` environment variables**, plus validation that rejects contradictory settings at `enable()` rather than misbehaving at request time.
- Coverage extended to embeddings, the OpenAI Responses API, Anthropic token counting, and both Google SDKs (`google-generativeai` and `google-genai`).
- `register_interceptor()` for adding providers without modifying the package.
- Type hints throughout, with `py.typed`.
- A test suite of 300+ tests running against fake SDKs, plus CI across Python 3.8-3.13 on Linux, macOS, and Windows.

### Changed

- **Cache keys are computed differently, so v0.1 entries are discarded on first use.** The old `cache` table is dropped rather than migrated: its rows were keyed by rules this version no longer uses, and keeping them would serve responses that do not correspond to the request that produced them.
- SQLite now uses WAL journaling and one connection per thread, so readers no longer block on a concurrent writer.
- `get_stats()` returns `hit_rate` as a float (`0.87`) rather than a string (`"87.0%"`), and adds token, cost, latency-percentile, and per-model breakdowns.
- `enable()` is safe to call more than once; a second call reconfigures rather than layering a second set of patches.
- Errors now derive from `AICacheError`. `NotEnabledError` subclasses `RuntimeError`, so existing `except RuntimeError` handlers keep working.
- `ttl` accepts human durations (`"30m"`, `"7d"`) alongside seconds.
- A missing provider SDK is a debug-level skip; an SDK that is present but unexpectedly shaped is a warning, because it means caching is silently not happening.

### Deprecated

- `ai_cache.cache_engine.CacheEngine` - import from `ai_cache` instead. It still works and emits a `DeprecationWarning`; it will be removed in 1.0. Its old `get`/`set` methods are deliberately not reimplemented, because `lookup()` returns a `LookupResult` where `get()` returned a bare payload, and silently changing what a call returns is worse than failing clearly.

### Security

- Prompt excerpts stored for CLI inspection can be disabled with `collect_prompt_excerpts=False`. See [SECURITY.md](SECURITY.md) for what the cache file contains and how to treat it.

## [0.1.1] - 2025-11-17

### Changed

- Improved README and `.gitignore`.

## [0.1.0] - 2025-11-17

Initial release: SQLite-backed caching with SHA-256 fingerprinting, optional TTL, and interceptors for OpenAI, Anthropic, and Google Gemini.

[0.2.0]: https://github.com/Abdur-Rafay-AR/ai-cache/releases/tag/v0.2.0
[0.1.1]: https://github.com/Abdur-Rafay-AR/ai-cache/releases/tag/v0.1.1
[0.1.0]: https://github.com/Abdur-Rafay-AR/ai-cache/releases/tag/v0.1.0
