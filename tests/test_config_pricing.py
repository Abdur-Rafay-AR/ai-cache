"""Configuration validation, environment loading, and pricing lookup."""

from __future__ import annotations

import pytest

from ai_cache._types import Usage
from ai_cache.config import CacheConfig, _parse_duration, _parse_size
from ai_cache.errors import ConfigurationError
from ai_cache.pricing import estimate_cost, is_known, lookup, register


class TestParsing:
    @pytest.mark.parametrize(
        "text,expected",
        [("500MB", 500_000_000), ("1GB", 1_000_000_000), ("2KiB", 2048), ("1024", 1024)],
    )
    def test_sizes(self, text: str, expected: int) -> None:
        assert _parse_size(text) == expected

    @pytest.mark.parametrize(
        "text,expected",
        [("30s", 30), ("15m", 900), ("2h", 7200), ("7d", 604800), ("1w", 604800), (60, 60)],
    )
    def test_durations(self, text, expected: float) -> None:
        assert _parse_duration(text) == expected

    def test_malformed_values_are_rejected(self) -> None:
        with pytest.raises(ConfigurationError):
            _parse_size("not-a-size")
        with pytest.raises(ConfigurationError):
            _parse_duration("soon")


class TestValidation:
    def test_defaults_are_valid(self) -> None:
        assert CacheConfig().backend == "sqlite"

    def test_unknown_backend_is_rejected(self) -> None:
        with pytest.raises(ConfigurationError, match="Unknown backend"):
            CacheConfig(backend="postgres")

    def test_unknown_eviction_policy_is_rejected(self) -> None:
        with pytest.raises(ConfigurationError, match="Unknown eviction"):
            CacheConfig(eviction="random")

    def test_redis_requires_a_url(self) -> None:
        with pytest.raises(ConfigurationError, match="requires redis_url"):
            CacheConfig(backend="redis")

    def test_read_only_and_write_only_conflict(self) -> None:
        with pytest.raises(ConfigurationError, match="mutually exclusive"):
            CacheConfig(read_only=True, write_only=True)

    def test_include_only_and_ignore_conflict(self) -> None:
        with pytest.raises(ConfigurationError):
            CacheConfig(include_only_params={"messages"}, ignore_params={"model"})

    @pytest.mark.parametrize("threshold", [0.0, 1.5, -0.2])
    def test_similarity_threshold_bounds(self, threshold: float) -> None:
        with pytest.raises(ConfigurationError):
            CacheConfig(similarity_threshold=threshold)

    def test_non_positive_ttl_is_rejected(self) -> None:
        with pytest.raises(ConfigurationError, match="ttl must be positive"):
            CacheConfig(ttl=0)

    def test_human_values_are_normalized_on_construction(self) -> None:
        config = CacheConfig(ttl="1h", max_size_bytes="10MB")
        assert config.ttl == 3600
        assert config.max_size_bytes == 10_000_000

    def test_evolve_returns_a_validated_copy(self) -> None:
        config = CacheConfig().evolve(ttl="2h")
        assert config.ttl == 7200
        with pytest.raises(ConfigurationError):
            CacheConfig().evolve(backend="nope")


class TestEnvironment:
    def test_variables_are_read(self, monkeypatch) -> None:
        monkeypatch.setenv("AI_CACHE_TTL", "45m")
        monkeypatch.setenv("AI_CACHE_BACKEND", "memory")
        monkeypatch.setenv("AI_CACHE_NAMESPACE", "ci")
        config = CacheConfig.from_env()
        assert config.ttl == 2700
        assert config.backend == "memory"
        assert config.namespace == "ci"

    def test_explicit_arguments_beat_the_environment(self, monkeypatch) -> None:
        """A hard-coded setting must not be overridden by a stray shell var."""
        monkeypatch.setenv("AI_CACHE_BACKEND", "memory")
        assert CacheConfig.from_env(backend="sqlite").backend == "sqlite"

    def test_booleans_accept_common_spellings(self, monkeypatch) -> None:
        monkeypatch.setenv("AI_CACHE_READ_ONLY", "yes")
        assert CacheConfig.from_env().read_only is True

    def test_invalid_booleans_are_rejected(self, monkeypatch) -> None:
        monkeypatch.setenv("AI_CACHE_READ_ONLY", "perhaps")
        with pytest.raises(ConfigurationError):
            CacheConfig.from_env()

    def test_provider_lists_are_split(self, monkeypatch) -> None:
        monkeypatch.setenv("AI_CACHE_PROVIDERS", "openai, anthropic")
        assert CacheConfig.from_env().providers == ("openai", "anthropic")

    def test_describe_is_json_safe(self) -> None:
        import json

        json.dumps(CacheConfig().describe())


class TestPricing:
    def test_exact_matches(self) -> None:
        price = lookup("gpt-4o")
        assert price is not None and price.input_usd == 2.50

    def test_dated_snapshots_inherit_the_base_rate(self) -> None:
        """Providers append dates on every release; exact-match-only goes stale."""
        assert lookup("gpt-4o-2024-08-06") == lookup("gpt-4o")
        assert lookup("claude-3-5-sonnet-20241022") == lookup("claude-3-5-sonnet")

    def test_routed_prefixes_resolve(self) -> None:
        assert lookup("models/gemini-1.5-pro") is not None

    def test_longest_prefix_wins(self) -> None:
        """gpt-4o-mini must not resolve to the more expensive gpt-4o."""
        assert lookup("gpt-4o-mini") != lookup("gpt-4o")
        assert lookup("gpt-4o-mini").input_usd == 0.15

    def test_unknown_models_return_none(self) -> None:
        assert lookup("totally-made-up-model-xyz") is None
        assert is_known("totally-made-up-model-xyz") is False

    def test_cost_uses_input_and_output_rates_separately(self) -> None:
        # gpt-4o: $2.50/M in, $10.00/M out
        assert estimate_cost("gpt-4o", Usage(1_000_000, 1_000_000)) == pytest.approx(12.50)

    def test_unknown_models_cost_zero_rather_than_wrong(self) -> None:
        assert estimate_cost("unknown-model", Usage(1000, 1000)) == 0.0

    def test_a_total_only_report_is_split_rather_than_dropped(self) -> None:
        assert estimate_cost("gpt-4o", Usage(total_tokens=1000)) > 0

    def test_custom_rates_can_be_registered(self) -> None:
        register("my-finetune-v3", input_usd=1.5, output_usd=6.0)
        assert estimate_cost("my-finetune-v3", Usage(1_000_000, 0)) == pytest.approx(1.5)

    def test_negative_rates_are_rejected(self) -> None:
        with pytest.raises(ValueError):
            register("bad", input_usd=-1, output_usd=1)
