"""Tests for request canonicalization and key derivation.

These are the highest-value tests in the suite. A key bug does not cause a
crash -- it causes a wrong answer to be served confidently, which is the worst
failure mode a cache has.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum

import pytest

from ai_cache.errors import SerializationError
from ai_cache.keys import KeyBuilder, canonicalize, prompt_excerpt

MESSAGES = [{"role": "user", "content": "What is Python?"}]


@pytest.fixture
def builder() -> KeyBuilder:
    return KeyBuilder()


class TestDeterminism:
    def test_identical_requests_share_a_key(self, builder: KeyBuilder) -> None:
        request = {"messages": MESSAGES, "temperature": 0}
        assert builder.build("openai", "gpt-4o", request) == builder.build(
            "openai", "gpt-4o", dict(request)
        )

    def test_key_is_stable_across_dict_ordering(self, builder: KeyBuilder) -> None:
        a = builder.build("openai", "gpt-4o", {"messages": MESSAGES, "max_tokens": 10})
        b = builder.build("openai", "gpt-4o", {"max_tokens": 10, "messages": MESSAGES})
        assert a == b

    def test_different_content_differs(self, builder: KeyBuilder) -> None:
        a = builder.build("openai", "gpt-4o", {"messages": MESSAGES})
        b = builder.build("openai", "gpt-4o", {"messages": [{"role": "user", "content": "Other"}]})
        assert a != b

    def test_message_order_matters(self, builder: KeyBuilder) -> None:
        """Conversations are ordered; reversing them is a different request."""
        first = [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
        assert builder.build("openai", "gpt-4o", {"messages": first}) != builder.build(
            "openai", "gpt-4o", {"messages": list(reversed(first))}
        )

    def test_provider_and_model_are_part_of_the_key(self, builder: KeyBuilder) -> None:
        request = {"messages": MESSAGES}
        assert builder.build("openai", "gpt-4o", request) != builder.build(
            "anthropic", "gpt-4o", request
        )
        assert builder.build("openai", "gpt-4o", request) != builder.build(
            "openai", "gpt-4o-mini", request
        )

    def test_key_version_invalidates_old_entries(self) -> None:
        request = {"messages": MESSAGES}
        assert KeyBuilder(version=2).build("openai", "gpt-4o", request) != KeyBuilder(
            version=3
        ).build("openai", "gpt-4o", request)


class TestVolatileParameters:
    @pytest.mark.parametrize(
        "param,value",
        [
            ("timeout", 30),
            ("extra_headers", {"x-trace": "abc"}),
            ("user", "user-123"),
            ("request_id", "req-9"),
            ("metadata", {"run": 1}),
        ],
    )
    def test_transport_noise_does_not_change_the_key(
        self, builder: KeyBuilder, param: str, value: object
    ) -> None:
        base = builder.build("openai", "gpt-4o", {"messages": MESSAGES})
        with_param = builder.build("openai", "gpt-4o", {"messages": MESSAGES, param: value})
        assert base == with_param

    def test_explicit_none_matches_omitted(self, builder: KeyBuilder) -> None:
        """`create(m, top_p=None)` and `create(m)` are the same call."""
        assert builder.build("openai", "gpt-4o", {"messages": MESSAGES}) == builder.build(
            "openai", "gpt-4o", {"messages": MESSAGES, "top_p": None}
        )

    def test_callbacks_are_excluded(self, builder: KeyBuilder) -> None:
        """A callback's identity changes per process but not the response."""
        assert builder.build("openai", "gpt-4o", {"messages": MESSAGES}) == builder.build(
            "openai", "gpt-4o", {"messages": MESSAGES, "on_chunk": lambda c: None}
        )

    def test_semantic_parameters_are_included(self, builder: KeyBuilder) -> None:
        """Parameters that shape the response must fragment the cache."""
        base = builder.build("openai", "gpt-4o", {"messages": MESSAGES})
        for param, value in (
            ("seed", 42),
            ("response_format", {"type": "json_object"}),
            ("tools", [{"type": "function"}]),
            ("max_tokens", 100),
        ):
            assert builder.build("openai", "gpt-4o", {"messages": MESSAGES, param: value}) != base

    def test_ignore_list_is_honored(self) -> None:
        builder = KeyBuilder(ignore={"max_tokens"})
        assert builder.build("openai", "gpt-4o", {"messages": MESSAGES}) == builder.build(
            "openai", "gpt-4o", {"messages": MESSAGES, "max_tokens": 500}
        )

    def test_include_only_ignores_everything_else(self) -> None:
        builder = KeyBuilder(include_only={"messages"})
        assert builder.build(
            "openai", "gpt-4o", {"messages": MESSAGES, "max_tokens": 1}
        ) == builder.build("openai", "gpt-4o", {"messages": MESSAGES, "max_tokens": 999})


class TestSentinels:
    def test_not_given_sentinel_is_dropped(self, builder: KeyBuilder) -> None:
        """openai's NOT_GIVEN default must not fragment the cache."""

        class NotGiven:
            def __repr__(self) -> str:
                return "NOT_GIVEN"

        assert builder.build("openai", "gpt-4o", {"messages": MESSAGES}) == builder.build(
            "openai", "gpt-4o", {"messages": MESSAGES, "top_p": NotGiven()}
        )


class TestCanonicalize:
    def test_integral_floats_collapse_to_int(self) -> None:
        """Providers coerce 1.0 to 1 on the wire; the key should agree."""
        assert canonicalize(1.0) == canonicalize(1) == 1

    def test_negative_zero_normalizes(self) -> None:
        assert canonicalize(-0.0) == canonicalize(0.0)

    def test_enums_reduce_to_values(self) -> None:
        class Role(Enum):
            USER = "user"

        assert canonicalize(Role.USER) == "user"

    def test_dataclasses_reduce_to_fields(self) -> None:
        @dataclass
        class Message:
            role: str
            content: str

        assert canonicalize(Message("user", "hi")) == {"role": "user", "content": "hi"}

    def test_sets_are_order_independent(self) -> None:
        assert canonicalize({"b", "a"}) == canonicalize({"a", "b"})

    def test_pydantic_style_objects_use_model_dump(self) -> None:
        class Model:
            def model_dump(self, exclude_none: bool = False) -> dict:
                return {"role": "user"}

        assert canonicalize(Model()) == {"role": "user"}

    def test_generators_are_refused_not_consumed(self) -> None:
        """Hashing a generator would silently empty the caller's request."""
        with pytest.raises(SerializationError, match="consumable iterator"):
            canonicalize(x for x in range(3))

    def test_deeply_nested_input_is_refused(self) -> None:
        payload: object = "leaf"
        for _ in range(70):
            payload = {"n": payload}
        with pytest.raises(SerializationError):
            canonicalize(payload)

    def test_output_is_json_serializable(self) -> None:
        class Opaque:
            pass

        json.dumps(canonicalize({"a": Opaque(), "b": b"bytes", "c": {1, 2}}))


class TestDeterminismHeuristic:
    @pytest.mark.parametrize(
        "request_data,expected",
        [
            ({"temperature": 0}, True),
            ({"temperature": 0.0}, True),
            ({"seed": 42}, True),
            ({"top_p": 0}, True),
            ({"temperature": 0.7}, False),
            ({}, False),
            ({"max_tokens": 10}, False),
        ],
    )
    def test_is_deterministic(self, request_data: dict, expected: bool) -> None:
        assert KeyBuilder.is_deterministic(request_data) is expected

    def test_sampling_summary_reports_only_present_knobs(self) -> None:
        assert KeyBuilder.sampling_summary({"temperature": 0.7, "messages": []}) == {
            "temperature": 0.7
        }


class TestExplain:
    def test_explain_returns_key_and_normalized_request(self, builder: KeyBuilder) -> None:
        key, normalized = builder.explain("openai", "gpt-4o", {"messages": MESSAGES, "timeout": 30})
        assert key == builder.build("openai", "gpt-4o", {"messages": MESSAGES})
        assert "timeout" not in normalized
        assert "messages" in normalized


class TestPromptExcerpt:
    def test_extracts_the_last_user_message(self) -> None:
        excerpt = prompt_excerpt(
            {
                "messages": [
                    {"role": "user", "content": "first"},
                    {"role": "user", "content": "second"},
                ]
            }
        )
        assert excerpt == "second"

    def test_handles_multimodal_content_blocks(self) -> None:
        excerpt = prompt_excerpt(
            {"messages": [{"role": "user", "content": [{"type": "text", "text": "described"}]}]}
        )
        assert "described" in excerpt

    def test_truncates_long_prompts(self) -> None:
        excerpt = prompt_excerpt({"prompt": "x" * 5000})
        assert len(excerpt) <= 241

    def test_never_raises_on_odd_input(self) -> None:
        assert isinstance(prompt_excerpt({"unexpected": object()}), str)


class TestNamespaces:
    def test_namespaces_partition_the_keyspace(self, builder: KeyBuilder) -> None:
        request = {"messages": MESSAGES}
        assert builder.build("openai", "gpt-4o", request, namespace="a") != builder.build(
            "openai", "gpt-4o", request, namespace="b"
        )

    def test_extra_discriminators_change_the_key(self, builder: KeyBuilder) -> None:
        request = {"messages": MESSAGES}
        assert builder.build("openai", "gpt-4o", request) != builder.build(
            "openai", "gpt-4o", request, extra={"tenant": "acme"}
        )
