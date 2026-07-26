"""Backend conformance tests.

Every backend is exercised through the same parametrized suite, so a new
backend proves it honors the contract rather than merely compiling.
"""

from __future__ import annotations

import threading
import time
from typing import Iterator

import pytest

from ai_cache._types import CacheEntry, Usage
from ai_cache.backends import MemoryBackend, NullBackend, SQLiteBackend, TieredBackend
from ai_cache.backends.sqlite import _pack_embedding, _unpack_embedding


@pytest.fixture(params=["memory", "sqlite", "tiered"])
def backend(request, tmp_path) -> Iterator[object]:
    if request.param == "memory":
        instance = MemoryBackend()
    elif request.param == "sqlite":
        instance = SQLiteBackend(tmp_path / "cache.db")
    else:
        instance = TieredBackend.with_memory(SQLiteBackend(tmp_path / "tiered.db"), 16)
    yield instance
    instance.close()


def make_entry(key: str = "k1", **kwargs) -> CacheEntry:
    defaults = dict(
        key=key,
        provider="openai",
        model="gpt-4o",
        payload={"content": "hello"},
        size_bytes=100,
    )
    defaults.update(kwargs)
    return CacheEntry(**defaults)


class TestContract:
    def test_set_then_get_roundtrips(self, backend) -> None:
        backend.set(make_entry())
        found = backend.get("k1")
        assert found is not None
        assert found.payload == {"content": "hello"}
        assert found.model == "gpt-4o"

    def test_missing_key_returns_none(self, backend) -> None:
        assert backend.get("absent") is None

    def test_set_replaces_rather_than_duplicating(self, backend) -> None:
        backend.set(make_entry(payload={"v": 1}))
        backend.set(make_entry(payload={"v": 2}))
        assert backend.count() == 1
        assert backend.get("k1").payload == {"v": 2}

    def test_delete_reports_whether_it_existed(self, backend) -> None:
        backend.set(make_entry())
        assert backend.delete("k1") is True
        assert backend.delete("k1") is False
        assert backend.get("k1") is None

    def test_namespaces_are_isolated(self, backend) -> None:
        backend.set(make_entry(namespace="a", payload={"n": "a"}))
        backend.set(make_entry(namespace="b", payload={"n": "b"}))
        assert backend.get("k1", "a").payload == {"n": "a"}
        assert backend.get("k1", "b").payload == {"n": "b"}
        assert backend.count() == 2

    def test_clear_can_target_one_namespace(self, backend) -> None:
        backend.set(make_entry(key="x", namespace="a"))
        backend.set(make_entry(key="y", namespace="b"))
        backend.clear("a")
        assert backend.get("x", "a") is None
        assert backend.get("y", "b") is not None

    def test_touch_increments_hits(self, backend) -> None:
        backend.set(make_entry())
        backend.touch("k1")
        backend.touch("k1")
        assert backend.get("k1").hits == 2

    def test_total_size_sums_payloads(self, backend) -> None:
        backend.set(make_entry(key="a", size_bytes=100))
        backend.set(make_entry(key="b", size_bytes=250))
        assert backend.total_size() == 350

    def test_usage_and_cost_survive_a_roundtrip(self, backend) -> None:
        backend.set(make_entry(usage=Usage(10, 20, 30), cost_usd=0.5))
        found = backend.get("k1")
        assert found.usage.prompt_tokens == 10
        assert found.cost_usd == 0.5


class TestExpiry:
    def test_purge_removes_only_expired_entries(self, backend) -> None:
        now = time.time()
        backend.set(make_entry(key="fresh", expires_at=now + 3600))
        backend.set(make_entry(key="stale", expires_at=now - 1))
        backend.set(make_entry(key="eternal", expires_at=None))
        assert backend.purge_expired() == 1
        assert backend.get("stale") is None
        assert backend.get("fresh") is not None
        assert backend.get("eternal") is not None

    def test_backends_do_not_hide_expired_entries_on_read(self, backend) -> None:
        """Expiry is the engine's call, so serve_stale_on_error stays possible."""
        backend.set(make_entry(expires_at=time.time() - 1))
        found = backend.get("k1")
        assert found is not None and found.is_expired()


class TestFiltering:
    @pytest.fixture(autouse=True)
    def _populate(self, backend) -> None:
        backend.set(make_entry(key="a", provider="openai", model="gpt-4o", tags=["x"]))
        backend.set(make_entry(key="b", provider="openai", model="gpt-4o-mini"))
        backend.set(make_entry(key="c", provider="anthropic", model="claude-3-5-sonnet"))

    def test_invalidate_by_provider(self, backend) -> None:
        assert backend.invalidate(provider="openai") == 2
        assert backend.count() == 1

    def test_invalidate_by_model(self, backend) -> None:
        assert backend.invalidate(model="gpt-4o") == 1
        assert backend.count() == 2

    def test_invalidate_by_tag(self, backend) -> None:
        assert backend.invalidate(tag="x") == 1
        assert backend.get("a") is None

    def test_invalidate_combines_filters_with_and(self, backend) -> None:
        assert backend.invalidate(provider="openai", model="claude-3-5-sonnet") == 0
        assert backend.count() == 3

    def test_invalidate_by_age(self, backend) -> None:
        backend.set(make_entry(key="old", created_at=time.time() - 10_000))
        assert backend.invalidate(older_than=time.time() - 5_000) == 1
        assert backend.get("old") is None

    def test_iter_entries_filters_and_limits(self, backend) -> None:
        assert len(list(backend.iter_entries(provider="openai"))) == 2
        assert len(list(backend.iter_entries(limit=1))) == 1


class TestEviction:
    def test_lru_evicts_the_least_recently_used(self, backend) -> None:
        for i in range(5):
            backend.set(make_entry(key=f"k{i}", accessed_at=1000 + i))
        assert backend.enforce_limits(max_entries=2, max_size_bytes=None, policy="lru") == 3
        assert backend.get("k0") is None
        assert backend.get("k4") is not None

    def test_lfu_evicts_the_least_frequently_used(self, backend) -> None:
        backend.set(make_entry(key="rare", hits=1))
        backend.set(make_entry(key="common", hits=99))
        backend.enforce_limits(max_entries=1, max_size_bytes=None, policy="lfu")
        assert backend.get("common") is not None
        assert backend.get("rare") is None

    def test_fifo_evicts_the_oldest(self, backend) -> None:
        backend.set(make_entry(key="old", created_at=1000))
        backend.set(make_entry(key="new", created_at=2000))
        backend.enforce_limits(max_entries=1, max_size_bytes=None, policy="fifo")
        assert backend.get("new") is not None
        assert backend.get("old") is None

    def test_size_limit_evicts_until_it_fits(self, backend) -> None:
        for i in range(5):
            backend.set(make_entry(key=f"k{i}", size_bytes=100, accessed_at=1000 + i))
        backend.enforce_limits(max_entries=None, max_size_bytes=250, policy="lru")
        assert backend.total_size() <= 250

    def test_policy_none_evicts_nothing(self, backend) -> None:
        for i in range(5):
            backend.set(make_entry(key=f"k{i}"))
        assert backend.enforce_limits(max_entries=1, max_size_bytes=None, policy="none") == 0
        assert backend.count() == 5

    def test_no_limits_means_no_eviction(self, backend) -> None:
        backend.set(make_entry())
        assert backend.enforce_limits(None, None, "lru") == 0


class TestSQLiteSpecifics:
    def test_data_survives_reopening(self, tmp_path) -> None:
        path = tmp_path / "persist.db"
        first = SQLiteBackend(path)
        first.set(make_entry())
        first.close()

        second = SQLiteBackend(path)
        assert second.get("k1").payload == {"content": "hello"}
        second.close()

    def test_wal_mode_is_enabled(self, tmp_path) -> None:
        """WAL is what stops readers blocking on a concurrent writer."""
        backend = SQLiteBackend(tmp_path / "wal.db")
        mode = backend._conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode.lower() == "wal"
        backend.close()

    def test_concurrent_writers_do_not_lose_entries(self, tmp_path) -> None:
        backend = SQLiteBackend(tmp_path / "threads.db")
        errors: list = []

        def writer(start: int) -> None:
            try:
                for i in range(start, start + 25):
                    backend.set(make_entry(key=f"k{i}"))
                    backend.get(f"k{i}")
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(n * 25,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert backend.count() == 100
        backend.close()

    def test_v1_table_is_dropped_rather_than_trusted(self, tmp_path) -> None:
        """v0.1 rows were keyed by different rules, so they cannot be reused."""
        import sqlite3

        path = tmp_path / "legacy.db"
        with sqlite3.connect(path) as conn:
            conn.execute("CREATE TABLE cache (fingerprint TEXT PRIMARY KEY, response TEXT)")
            conn.execute("INSERT INTO cache VALUES ('old', '{}')")
            conn.commit()

        backend = SQLiteBackend(path)
        tables = {
            row[0]
            for row in backend._conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert "cache" not in tables
        assert "entries" in tables
        backend.close()

    def test_embeddings_roundtrip_through_packed_floats(self) -> None:
        vector = [0.1, -0.25, 0.5, 1.0]
        restored = _unpack_embedding(_pack_embedding(vector))
        assert restored is not None
        assert all(abs(a - b) < 1e-6 for a, b in zip(vector, restored))

    def test_empty_embedding_packs_to_none(self) -> None:
        assert _pack_embedding(None) is None
        assert _unpack_embedding(None) is None

    def test_aggregate_rolls_up_by_model(self, tmp_path) -> None:
        backend = SQLiteBackend(tmp_path / "agg.db")
        backend.set(make_entry(key="a", model="gpt-4o", hits=2, cost_usd=0.5))
        backend.set(make_entry(key="b", model="gpt-4o-mini", hits=1, cost_usd=0.1))
        rollup = backend.aggregate()["by_model"]
        assert len(rollup) == 2
        assert rollup[0]["saved_usd"] == 1.0  # 2 hits x $0.50
        backend.close()


class TestTiered:
    def test_cold_hits_are_promoted_to_the_hot_tier(self, tmp_path) -> None:
        cold = SQLiteBackend(tmp_path / "cold.db")
        tiered = TieredBackend.with_memory(cold, max_entries=8)
        cold.set(make_entry())

        assert tiered.hot.get("k1") is None
        assert tiered.get("k1") is not None
        assert tiered.hot.get("k1") is not None
        tiered.close()

    def test_writes_reach_both_tiers(self, tmp_path) -> None:
        tiered = TieredBackend.with_memory(SQLiteBackend(tmp_path / "c.db"), 8)
        tiered.set(make_entry())
        assert tiered.hot.get("k1") is not None
        assert tiered.cold.get("k1") is not None
        tiered.close()

    def test_eviction_clears_hot_so_tiers_stay_consistent(self, tmp_path) -> None:
        """A cold eviction must not leave the entry servable from hot."""
        tiered = TieredBackend.with_memory(SQLiteBackend(tmp_path / "c.db"), 8)
        for i in range(4):
            tiered.set(make_entry(key=f"k{i}", accessed_at=1000 + i))
        tiered.enforce_limits(max_entries=1, max_size_bytes=None, policy="lru")
        assert tiered.hot.count() == 0
        tiered.close()


class TestMemoryBounds:
    def test_max_entries_bounds_growth(self) -> None:
        backend = MemoryBackend(max_entries=3)
        for i in range(10):
            backend.set(make_entry(key=f"k{i}"))
        assert backend.count() == 3
        assert backend.get("k9") is not None


class TestNullBackend:
    def test_never_stores_anything(self) -> None:
        backend = NullBackend()
        backend.set(make_entry())
        assert backend.get("k1") is None
        assert backend.count() == 0
