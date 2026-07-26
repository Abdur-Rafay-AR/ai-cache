"""Serialization tests, including the v0.1 response-reconstruction failure."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass

import pytest

from ai_cache._types import Usage
from ai_cache.serialization import (
    AttrDict,
    extract_usage,
    restore_response,
    serialize_response,
)
from conftest import FakeCompletion


class TestRoundTrip:
    def test_sdk_objects_keep_their_type(self) -> None:
        """v0.1 rebuilt responses as a synthesized class, breaking isinstance."""
        original = FakeCompletion("hello")
        restored = restore_response(serialize_response(original))

        assert isinstance(restored, FakeCompletion)
        assert restored.choices[0].message.content == "hello"

    def test_plain_dicts_keep_attribute_and_item_access(self) -> None:
        payload = {"choices": [{"message": {"content": "hi"}}]}
        restored = restore_response(serialize_response(payload))

        assert restored.choices[0].message.content == "hi"
        assert restored["choices"][0]["message"]["content"] == "hi"

    def test_the_v1_reconstruction_bug_is_gone(self) -> None:
        """type("X", (), d)() made keys into class attributes, so nested data
        stayed dicts and item access raised TypeError."""
        restored = restore_response(serialize_response({"choices": [1, 2]}))
        assert restored["choices"] == [1, 2]  # would have raised under v0.1

    def test_scalars_survive(self) -> None:
        for value in ("text", 42, 3.14, True, None):
            assert restore_response(serialize_response(value)) == value

    def test_datetimes_become_iso_strings(self) -> None:
        envelope = serialize_response({"created": dt.datetime(2024, 1, 1, 12, 0)})
        assert envelope["data"]["created"] == "2024-01-01T12:00:00"

    def test_dataclasses_are_reduced_to_fields(self) -> None:
        @dataclass
        class Response:
            text: str

        assert serialize_response(Response("hi"))["data"] == {"text": "hi"}

    def test_envelopes_are_json_serializable(self) -> None:
        json.dumps(serialize_response(FakeCompletion("hi")))

    def test_unknown_classes_degrade_to_attrdict(self) -> None:
        """A class that no longer exists must not make the entry unreadable."""
        envelope = {
            "__ai_cache_version__": 1,
            "__class__": "no.such.module:Gone",
            "data": {"content": "still readable"},
        }
        restored = restore_response(envelope)
        assert restored.content == "still readable"

    def test_pre_envelope_payloads_still_load(self) -> None:
        """Entries written before envelopes existed must not crash on read."""
        restored = restore_response({"content": "legacy"})
        assert restored["content"] == "legacy"


class TestAttrDict:
    def test_supports_both_access_styles(self) -> None:
        data = AttrDict({"a": 1, "nested": {"b": 2}})
        assert data.a == 1 and data["a"] == 1
        assert data.nested.b == 2

    def test_lists_of_mappings_are_wrapped(self) -> None:
        data = AttrDict({"results": [{"x": 1}]})
        assert data.results[0].x == 1

    def test_stored_keys_shadow_dict_methods(self) -> None:
        """A response field named `items` must return data, not a bound method."""
        data = AttrDict({"items": [{"x": 1}], "get": "a value"})
        assert data.items[0].x == 1
        assert data.get == "a value"

    def test_dict_methods_still_work_when_not_shadowed(self) -> None:
        data = AttrDict({"a": 1})
        assert list(data.keys()) == ["a"]
        assert data.get("a") == 1

    def test_missing_attributes_raise_a_helpful_error(self) -> None:
        with pytest.raises(AttributeError, match="Available: a, b"):
            AttrDict({"a": 1, "b": 2}).missing  # noqa: B018 - the access is the test

    def test_mimics_the_pydantic_interface(self) -> None:
        data = AttrDict({"a": 1})
        assert data.model_dump() == {"a": 1}
        assert data.dict() == {"a": 1}
        assert json.loads(data.json()) == {"a": 1}


class TestUsageExtraction:
    def test_openai_naming(self) -> None:
        usage = extract_usage({"usage": {"prompt_tokens": 10, "completion_tokens": 20}})
        assert usage.prompt_tokens == 10 and usage.completion_tokens == 20

    def test_anthropic_naming(self) -> None:
        usage = extract_usage({"usage": {"input_tokens": 5, "output_tokens": 15}})
        assert usage.prompt_tokens == 5 and usage.completion_tokens == 15

    def test_gemini_naming(self) -> None:
        usage = extract_usage(
            {"usage_metadata": {"prompt_token_count": 7, "candidates_token_count": 3}}
        )
        assert usage.prompt_tokens == 7 and usage.completion_tokens == 3

    def test_usage_is_found_inside_an_envelope(self) -> None:
        envelope = serialize_response({"usage": {"prompt_tokens": 1, "completion_tokens": 2}})
        assert extract_usage(envelope).known_total == 3

    def test_absent_usage_yields_all_none(self) -> None:
        usage = extract_usage({"choices": []})
        assert usage.prompt_tokens is None and usage.known_total == 0

    def test_known_total_derives_from_components(self) -> None:
        assert Usage(prompt_tokens=10, completion_tokens=5).known_total == 15

    def test_reported_total_is_preferred(self) -> None:
        assert Usage(prompt_tokens=10, completion_tokens=5, total_tokens=99).known_total == 99

    def test_zero_is_distinct_from_unreported(self) -> None:
        assert Usage(prompt_tokens=0).prompt_tokens == 0
        assert Usage().prompt_tokens is None
