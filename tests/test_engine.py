"""Engine policy tests: lookup, storage, scopes, TTL, and accounting."""

from __future__ import annotations

import threading
import time

import pytest

from ai_cache._types import CacheStatus
from ai_cache.config import CacheConfig
from ai_cache.engine import CacheEngine
from ai_cache.errors import BackendError

REQUEST = {"messages": [{"role": "user", "content": "hi"}], "temperature": 0}
RESPONSE = {
    "choices": [{"message": {"content": "hello"}}],
    "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
}


class TestLookupAndStore:
    def test_miss_then_hit(self, engine: CacheEngine) -> None:
        assert engine.lookup("openai", "gpt-4o", REQUEST).status is CacheStatus.MISS
        engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        result = engine.lookup("openai", "gpt-4o", REQUEST)
        assert result.status is CacheStatus.HIT
        assert bool(result) is True

    def test_hit_returns_the_stored_payload(self, engine: CacheEngine) -> None:
        engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        entry = engine.lookup("openai", "gpt-4o", REQUEST).entry
        assert entry is not None
        assert entry.payload["data"]["choices"][0]["message"]["content"] == "hello"

    def test_different_requests_do_not_collide(self, engine: CacheEngine) -> None:
        engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        other = {"messages": [{"role": "user", "content": "different"}]}
        assert engine.lookup("openai", "gpt-4o", other).status is CacheStatus.MISS

    def test_token_usage_is_extracted_from_the_response(self, engine: CacheEngine) -> None:
        entry = engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        assert entry is not None
        assert entry.usage.prompt_tokens == 1000
        assert entry.usage.completion_tokens == 500

    def test_cost_is_priced_from_usage(self, engine: CacheEngine) -> None:
        entry = engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        assert entry is not None
        # gpt-4o: $2.50/M input, $10.00/M output -> 1000 * 2.5e-6 + 500 * 1e-5
        assert entry.cost_usd == pytest.approx(0.0075)

    def test_unknown_models_price_at_zero_not_wrong(self, engine: CacheEngine) -> None:
        entry = engine.store("openai", "some-private-finetune", REQUEST, RESPONSE)
        assert entry is not None and entry.cost_usd == 0.0


class TestTTL:
    def test_entries_expire(self, tmp_path) -> None:
        engine = CacheEngine(CacheConfig(cache_dir=tmp_path, ttl=0.05))
        engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        assert engine.lookup("openai", "gpt-4o", REQUEST).status is CacheStatus.HIT
        time.sleep(0.1)
        assert engine.lookup("openai", "gpt-4o", REQUEST).status is CacheStatus.EXPIRED
        engine.close()

    def test_expired_entries_are_removed_on_read(self, tmp_path) -> None:
        engine = CacheEngine(CacheConfig(cache_dir=tmp_path, ttl=0.05))
        engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        time.sleep(0.1)
        engine.lookup("openai", "gpt-4o", REQUEST)
        assert engine.backend.count() == 0
        engine.close()

    def test_no_ttl_means_no_expiry(self, engine: CacheEngine) -> None:
        entry = engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        assert entry is not None and entry.expires_at is None


class TestScopes:
    def test_bypass_neither_reads_nor_writes(self, engine: CacheEngine) -> None:
        engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        with engine.bypass():
            assert engine.lookup("openai", "gpt-4o", REQUEST).status is CacheStatus.BYPASS
            assert engine.store("openai", "gpt-4o", REQUEST, RESPONSE) is None
        assert engine.lookup("openai", "gpt-4o", REQUEST).status is CacheStatus.HIT

    def test_refresh_ignores_hits_but_still_writes(self, engine: CacheEngine) -> None:
        engine.store("openai", "gpt-4o", REQUEST, {"v": 1})
        with engine.refresh():
            assert engine.lookup("openai", "gpt-4o", REQUEST).status is CacheStatus.BYPASS
            engine.store("openai", "gpt-4o", REQUEST, {"v": 2})
        entry = engine.lookup("openai", "gpt-4o", REQUEST).entry
        assert entry is not None and entry.payload["data"]["v"] == 2

    def test_namespace_scope_isolates_entries(self, engine: CacheEngine) -> None:
        with engine.scope(namespace="tenant-a"):
            engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        assert engine.lookup("openai", "gpt-4o", REQUEST).status is CacheStatus.MISS
        with engine.scope(namespace="tenant-a"):
            assert engine.lookup("openai", "gpt-4o", REQUEST).status is CacheStatus.HIT

    def test_tags_are_recorded_for_later_invalidation(self, engine: CacheEngine) -> None:
        with engine.scope(tags=["nightly"]):
            engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        assert engine.invalidate(tag="nightly") == 1

    def test_scope_ttl_overrides_the_global_setting(self, engine: CacheEngine) -> None:
        with engine.scope(ttl=60):
            entry = engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        assert entry is not None and entry.expires_at is not None

    def test_scopes_restore_on_exit(self, engine: CacheEngine) -> None:
        with engine.scope(namespace="temp"):
            assert engine.namespace == "temp"
        assert engine.namespace == "default"

    def test_scopes_are_thread_local(self, engine: CacheEngine) -> None:
        """Bypassing in one worker must not disable caching for a whole pool."""
        observed = []

        def worker() -> None:
            observed.append(engine.lookup("openai", "gpt-4o", REQUEST).status)

        engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        with engine.bypass():
            thread = threading.Thread(target=worker)
            thread.start()
            thread.join()

        assert observed == [CacheStatus.HIT]


class TestPolicy:
    def test_read_only_serves_but_never_writes(self, tmp_path) -> None:
        engine = CacheEngine(CacheConfig(cache_dir=tmp_path, read_only=True))
        assert engine.store("openai", "gpt-4o", REQUEST, RESPONSE) is None
        assert engine.backend.count() == 0
        engine.close()

    def test_write_only_populates_but_never_serves(self, tmp_path) -> None:
        engine = CacheEngine(CacheConfig(cache_dir=tmp_path, write_only=True))
        engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        assert engine.backend.count() == 1
        assert engine.lookup("openai", "gpt-4o", REQUEST).status is CacheStatus.BYPASS
        engine.close()

    def test_non_deterministic_requests_can_be_refused(self, tmp_path) -> None:
        engine = CacheEngine(CacheConfig(cache_dir=tmp_path, cache_non_deterministic=False))
        sampled = {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.9}
        assert engine.store("openai", "gpt-4o", sampled, RESPONSE) is None
        assert engine.store("openai", "gpt-4o", REQUEST, RESPONSE) is not None
        engine.close()

    def test_oversized_payloads_are_skipped(self, tmp_path) -> None:
        engine = CacheEngine(CacheConfig(cache_dir=tmp_path, max_payload_bytes=100))
        assert engine.store("openai", "gpt-4o", REQUEST, {"big": "x" * 10_000}) is None
        engine.close()


class TestResilience:
    def test_a_failing_backend_degrades_to_a_miss(self, engine: CacheEngine) -> None:
        """A cache must never take down the application it was added to speed up."""

        def explode(*args, **kwargs):
            raise BackendError("disk on fire")

        engine.backend.get = explode  # type: ignore[assignment]
        assert engine.lookup("openai", "gpt-4o", REQUEST).status is CacheStatus.MISS

    def test_a_failing_write_does_not_raise(self, engine: CacheEngine) -> None:
        def explode(*args, **kwargs):
            raise BackendError("read-only filesystem")

        engine.backend.set = explode  # type: ignore[assignment]
        assert engine.store("openai", "gpt-4o", REQUEST, RESPONSE) is None


class TestStats:
    def test_hits_and_misses_are_counted(self, engine: CacheEngine) -> None:
        engine.lookup("openai", "gpt-4o", REQUEST)
        engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        engine.lookup("openai", "gpt-4o", REQUEST)
        engine.lookup("openai", "gpt-4o", REQUEST)

        stats = engine.get_stats()
        assert stats["hits"] == 2
        assert stats["misses"] == 1
        assert stats["hit_rate"] == pytest.approx(2 / 3, abs=0.01)

    def test_savings_accumulate_across_hits(self, engine: CacheEngine) -> None:
        engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        engine.lookup("openai", "gpt-4o", REQUEST)
        engine.lookup("openai", "gpt-4o", REQUEST)
        stats = engine.get_stats()
        assert stats["cost_saved_usd"] == pytest.approx(0.015)
        assert stats["tokens_saved"] == 3000

    def test_unpriced_models_are_reported_not_hidden(self, engine: CacheEngine) -> None:
        engine.store("openai", "mystery-model", REQUEST, RESPONSE)
        engine.lookup("openai", "mystery-model", REQUEST)
        assert "openai/mystery-model" in engine.get_stats()["models_without_pricing"]

    def test_prometheus_output_is_well_formed(self, engine: CacheEngine) -> None:
        engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        engine.lookup("openai", "gpt-4o", REQUEST)
        text = engine.stats.to_prometheus()
        assert "# TYPE ai_cache_hits_total counter" in text
        assert "ai_cache_hits_total 1" in text


class TestEvents:
    def test_listeners_receive_hits_and_misses(self, engine: CacheEngine) -> None:
        seen = []
        engine.events.subscribe(seen.append)

        engine.lookup("openai", "gpt-4o", REQUEST)
        engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        engine.lookup("openai", "gpt-4o", REQUEST)

        assert [e.status for e in seen] == [CacheStatus.MISS, CacheStatus.HIT]

    def test_a_broken_listener_cannot_break_a_lookup(self, engine: CacheEngine) -> None:
        def sabotage(event):
            raise RuntimeError("metrics backend is down")

        engine.events.subscribe(sabotage)
        assert engine.lookup("openai", "gpt-4o", REQUEST).status is CacheStatus.MISS

    def test_unsubscribe_stops_delivery(self, engine: CacheEngine) -> None:
        seen = []
        unsubscribe = engine.events.subscribe(seen.append)
        engine.lookup("openai", "gpt-4o", REQUEST)
        unsubscribe()
        engine.lookup("openai", "gpt-4o", REQUEST)
        assert len(seen) == 1


class TestMaintenance:
    def test_maintain_reports_what_it_removed(self, tmp_path) -> None:
        engine = CacheEngine(CacheConfig(cache_dir=tmp_path, ttl=0.05, max_entries=100))
        engine.store("openai", "gpt-4o", REQUEST, RESPONSE)
        time.sleep(0.1)
        assert engine.maintain()["expired"] == 1
        engine.close()

    def test_limits_are_enforced_during_maintenance(self, tmp_path) -> None:
        engine = CacheEngine(CacheConfig(cache_dir=tmp_path, max_entries=2))
        for i in range(5):
            engine.store("openai", "gpt-4o", {"messages": [{"content": str(i)}]}, RESPONSE)
        engine.maintain()
        assert engine.backend.count() == 2
        engine.close()


class TestSemantic:
    def test_similar_prompts_hit_when_enabled(self, tmp_path) -> None:
        engine = CacheEngine(
            CacheConfig(cache_dir=tmp_path, semantic=True, similarity_threshold=0.6)
        )
        engine.store(
            "openai",
            "gpt-4o",
            {"messages": [{"role": "user", "content": "how do I sort a list in python"}]},
            RESPONSE,
        )
        result = engine.lookup(
            "openai",
            "gpt-4o",
            {"messages": [{"role": "user", "content": "how do I sort a python list"}]},
        )
        assert result.status is CacheStatus.SEMANTIC_HIT
        assert result.similarity is not None and result.similarity >= 0.6
        engine.close()

    def test_unrelated_prompts_still_miss(self, tmp_path) -> None:
        engine = CacheEngine(
            CacheConfig(cache_dir=tmp_path, semantic=True, similarity_threshold=0.9)
        )
        engine.store(
            "openai",
            "gpt-4o",
            {"messages": [{"role": "user", "content": "explain monetary policy"}]},
            RESPONSE,
        )
        result = engine.lookup(
            "openai",
            "gpt-4o",
            {"messages": [{"role": "user", "content": "best pasta recipe"}]},
        )
        assert result.status is CacheStatus.MISS
        engine.close()

    def test_a_different_model_never_matches_semantically(self, tmp_path) -> None:
        """A stored answer from one model is not a substitute for another."""
        engine = CacheEngine(
            CacheConfig(cache_dir=tmp_path, semantic=True, similarity_threshold=0.5)
        )
        prompt = {"messages": [{"role": "user", "content": "hello there friend"}]}
        engine.store("openai", "gpt-4o", prompt, RESPONSE)
        assert engine.lookup("openai", "gpt-4o-mini", prompt).status is CacheStatus.MISS
        engine.close()

    def test_semantic_is_off_by_default(self, engine: CacheEngine) -> None:
        assert engine.semantic is None
