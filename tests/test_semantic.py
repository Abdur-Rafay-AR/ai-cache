"""Semantic matching: embedding stability, similarity, and guardrails."""

from __future__ import annotations

import subprocess
import sys

import pytest

from ai_cache.config import CacheConfig
from ai_cache.engine import CacheEngine
from ai_cache.errors import ConfigurationError
from ai_cache.semantic import (
    SemanticIndex,
    cosine_similarity,
    hashing_embedder,
)


class TestCosineSimilarity:
    def test_identical_vectors_score_one(self) -> None:
        assert cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)

    def test_orthogonal_vectors_score_zero(self) -> None:
        assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)

    def test_opposite_vectors_score_minus_one(self) -> None:
        assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)

    def test_mismatched_or_empty_vectors_score_zero(self) -> None:
        assert cosine_similarity([1.0, 2.0], [1.0]) == 0.0
        assert cosine_similarity([], []) == 0.0

    def test_zero_vectors_do_not_divide_by_zero(self) -> None:
        assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0


class TestHashingEmbedder:
    def test_embeddings_are_unit_length(self) -> None:
        vector = hashing_embedder(128)("hello world")
        assert sum(v * v for v in vector) == pytest.approx(1.0)

    def test_the_same_text_embeds_identically(self) -> None:
        embed = hashing_embedder(128)
        assert embed("the same text") == embed("the same text")

    def test_similar_text_scores_higher_than_unrelated_text(self) -> None:
        embed = hashing_embedder(512)
        base = embed("how do I sort a list in python")
        similar = embed("how do I sort a python list")
        unrelated = embed("what is the capital of France")

        assert cosine_similarity(base, similar) > cosine_similarity(base, unrelated)

    def test_embeddings_are_stable_across_processes(self) -> None:
        """Python randomizes str hashing per run. If that leaked into the
        embedder, persisted vectors would stop matching after a restart and
        semantic caching would silently break across sessions."""
        script = (
            "import sys; sys.path.insert(0, 'src');"
            "from ai_cache.semantic import hashing_embedder;"
            "print(sum(hashing_embedder(64)('stable vector check')))"
        )
        runs = {
            subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            for _ in range(2)
        }
        assert len(runs) == 1, f"embedding changed between processes: {runs}"

    def test_empty_text_does_not_crash(self) -> None:
        assert hashing_embedder(16)("") == [0.0] * 16


class TestSemanticIndex:
    def test_a_bad_embedder_is_rejected_at_construction(self) -> None:
        with pytest.raises(ConfigurationError):
            SemanticIndex("not callable")  # type: ignore[arg-type]

    def test_an_out_of_range_threshold_is_rejected(self) -> None:
        with pytest.raises(ConfigurationError):
            SemanticIndex(hashing_embedder(), threshold=1.5)

    def test_an_embedding_failure_degrades_instead_of_raising(self) -> None:
        """An embedding provider outage must not break the caller's LLM call."""

        def broken(text: str):
            raise RuntimeError("embedding service is down")

        assert SemanticIndex(broken).embed("anything") is None

    def test_embeddings_are_memoized(self) -> None:
        calls = []

        def counting(text: str):
            calls.append(text)
            return hashing_embedder(32)(text)

        index = SemanticIndex(counting)
        index.embed("repeated")
        index.embed("repeated")
        assert len(calls) == 1

    def test_text_for_includes_the_whole_conversation(self) -> None:
        """A follow-up like "and in French?" means something different after a
        different preceding message."""
        text = SemanticIndex.text_for(
            {
                "system": "You are terse.",
                "messages": [
                    {"role": "user", "content": "What is Python?"},
                    {"role": "assistant", "content": "A language."},
                    {"role": "user", "content": "And in French?"},
                ],
            }
        )
        assert "You are terse." in text
        assert "What is Python?" in text
        assert "And in French?" in text

    def test_text_for_handles_multimodal_blocks(self) -> None:
        text = SemanticIndex.text_for(
            {"messages": [{"role": "user", "content": [{"type": "text", "text": "described"}]}]}
        )
        assert "described" in text

    def test_search_respects_the_threshold(self) -> None:
        index = SemanticIndex(hashing_embedder(64), threshold=0.99)
        embed = hashing_embedder(64)

        from ai_cache._types import CacheEntry

        entry = CacheEntry(
            key="k",
            provider="openai",
            model="gpt-4o",
            payload={},
            embedding=embed("completely unrelated content here"),
        )
        assert index.search(embed("nothing at all like it"), [entry]) is None

    def test_entries_without_embeddings_are_skipped(self) -> None:
        from ai_cache._types import CacheEntry

        index = SemanticIndex(hashing_embedder(64), threshold=0.1)
        entry = CacheEntry(key="k", provider="openai", model="gpt-4o", payload={})
        assert index.search([1.0] * 64, [entry]) is None


class TestSemanticAcrossBackends:
    @pytest.mark.parametrize("backend", ["memory", "sqlite"])
    def test_semantic_matching_works_on_every_backend(self, tmp_path, backend) -> None:
        """The memory backend once lacked iter_embeddings, so semantic lookup
        silently did nothing there."""
        engine = CacheEngine(
            CacheConfig(
                cache_dir=tmp_path,
                backend=backend,
                semantic=True,
                similarity_threshold=0.7,
            )
        )
        engine.store(
            "openai",
            "gpt-4o",
            {"messages": [{"role": "user", "content": "how do I reverse a list in python"}]},
            {"answer": "use [::-1]"},
        )
        result = engine.lookup(
            "openai",
            "gpt-4o",
            {"messages": [{"role": "user", "content": "how can I reverse a python list"}]},
        )
        assert result.status.value == "semantic_hit"
        engine.close()

    def test_semantic_hits_survive_reopening_the_store(self, tmp_path) -> None:
        """Persisted embeddings must still match after a restart."""
        config = CacheConfig(
            cache_dir=tmp_path, backend="sqlite", semantic=True, similarity_threshold=0.7
        )
        first = CacheEngine(config)
        first.store(
            "openai",
            "gpt-4o",
            {"messages": [{"role": "user", "content": "how do I reverse a list in python"}]},
            {"answer": "use [::-1]"},
        )
        first.close()

        second = CacheEngine(config)
        result = second.lookup(
            "openai",
            "gpt-4o",
            {"messages": [{"role": "user", "content": "how can I reverse a python list"}]},
        )
        assert result.status.value == "semantic_hit"
        second.close()
