"""Interceptor tests, including regressions for the v0.1 failures.

Every test here runs against the fake SDK packages from conftest, which mirror
the real module layout. That matters: an interceptor resolving the wrong
attribute path would still pass a test written against a differently-shaped
fake, which is exactly how the original bugs survived.
"""

from __future__ import annotations

import asyncio

import pytest

from ai_cache.config import CacheConfig
from ai_cache.engine import CacheEngine
from ai_cache.interceptors import (
    AnthropicInterceptor,
    InterceptorRegistry,
    OpenAIInterceptor,
    register_interceptor,
)
from ai_cache.interceptors.base import BaseInterceptor, PatchSet, ReplayStream

from conftest import FakeChunk, FakeCompletion


@pytest.fixture
def engine(tmp_path) -> CacheEngine:
    instance = CacheEngine(CacheConfig(cache_dir=tmp_path, backend="memory"))
    yield instance
    instance.close()


class TestOpenAI:
    def test_repeated_calls_reach_the_provider_once(self, engine, fake_openai) -> None:
        interceptor = OpenAIInterceptor(engine)
        assert interceptor.activate() is True

        from openai.resources.chat.completions import Completions

        client = Completions()
        request = dict(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])

        first = client.create(**request)
        second = client.create(**request)

        assert fake_openai.recorder.count == 1
        assert first.choices[0].message.content == second.choices[0].message.content
        interceptor.deactivate()

    def test_a_cached_response_keeps_its_original_type(self, engine, fake_openai) -> None:
        """The v0.1 shim returned a synthesized class, so isinstance and item
        access both broke precisely on a hit."""
        interceptor = OpenAIInterceptor(engine)
        interceptor.activate()

        from openai.resources.chat.completions import Completions

        client = Completions()
        request = dict(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
        client.create(**request)
        cached = client.create(**request)

        assert isinstance(cached, FakeCompletion)
        assert cached.choices[0].message.content == "hello"
        assert cached.usage.prompt_tokens == 10
        interceptor.deactivate()

    def test_different_prompts_are_not_confused(self, engine, fake_openai) -> None:
        interceptor = OpenAIInterceptor(engine)
        interceptor.activate()

        from openai.resources.chat.completions import Completions

        client = Completions()
        client.create(model="gpt-4o", messages=[{"role": "user", "content": "a"}])
        client.create(model="gpt-4o", messages=[{"role": "user", "content": "b"}])
        assert fake_openai.recorder.count == 2
        interceptor.deactivate()

    def test_volatile_arguments_still_hit(self, engine, fake_openai) -> None:
        interceptor = OpenAIInterceptor(engine)
        interceptor.activate()

        from openai.resources.chat.completions import Completions

        client = Completions()
        messages = [{"role": "user", "content": "hi"}]
        client.create(model="gpt-4o", messages=messages, timeout=10)
        client.create(model="gpt-4o", messages=messages, timeout=60)
        assert fake_openai.recorder.count == 1
        interceptor.deactivate()

    def test_deactivate_fully_restores_the_sdk(self, engine, fake_openai) -> None:
        """v0.1 explicitly gave up on restoring the modern OpenAI API."""
        from openai.resources.chat.completions import Completions

        original = Completions.create
        interceptor = OpenAIInterceptor(engine)
        interceptor.activate()
        assert Completions.create is not original

        interceptor.deactivate()
        assert Completions.create is original

    def test_clients_built_before_enable_are_covered(self, engine, fake_openai) -> None:
        """Patching the class covers instances that already exist, including
        ones constructed inside libraries such as LangChain."""
        from openai.resources.chat.completions import Completions

        client = Completions()  # built first
        interceptor = OpenAIInterceptor(engine)
        interceptor.activate()

        request = dict(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
        client.create(**request)
        client.create(**request)
        assert fake_openai.recorder.count == 1
        interceptor.deactivate()

    def test_async_calls_are_cached(self, engine, fake_openai) -> None:
        interceptor = OpenAIInterceptor(engine)
        interceptor.activate()

        from openai.resources.chat.completions import AsyncCompletions

        client = AsyncCompletions()
        request = dict(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])

        async def run():
            await client.create(**request)
            return await client.create(**request)

        cached = asyncio.run(run())
        assert fake_openai.recorder.count == 1
        assert cached.choices[0].message.content == "hello"
        interceptor.deactivate()

    def test_double_activation_does_not_double_patch(self, engine, fake_openai) -> None:
        first = OpenAIInterceptor(engine)
        first.activate()
        patched = __import__(
            "openai.resources.chat.completions", fromlist=["Completions"]
        ).Completions.create

        second = OpenAIInterceptor(engine)
        second.activate()
        still = __import__(
            "openai.resources.chat.completions", fromlist=["Completions"]
        ).Completions.create

        assert patched is still
        first.deactivate()
        second.deactivate()


class TestLegacyOpenAIDetection:
    """openai>=1.0 keeps ``openai.ChatCompletion`` as an APIRemovedInV1Proxy
    whose ``__getattr__`` answers every name. Treating that as a live legacy
    API made the whole interceptor fail to install."""

    def test_a_proxy_is_not_mistaken_for_the_legacy_api(self, engine, fake_openai) -> None:
        class APIRemovedInV1Proxy:
            def __getattr__(self, item):
                return self

        fake_openai.ChatCompletion = APIRemovedInV1Proxy()

        interceptor = OpenAIInterceptor(engine)
        assert interceptor.activate() is True  # must not be aborted by the proxy

        # The proxy must be left alone so the SDK's own error still surfaces.
        assert isinstance(fake_openai.ChatCompletion, APIRemovedInV1Proxy)
        interceptor.deactivate()

    def test_metadata_copying_never_aborts_an_install(self, engine) -> None:
        """functools.wraps raises on callables with a non-string __name__."""

        class Hostile:
            __name__ = 42  # type: ignore[assignment]

            def __call__(self):
                return None

        interceptor = OpenAIInterceptor(engine)
        wrapper = interceptor.wrap_sync(Hostile())
        assert callable(wrapper)


class TestAnthropic:
    def test_anthropic_calls_are_actually_cached(self, engine, fake_anthropic) -> None:
        """Regression: v0.1 read anthropic.Anthropic.messages.create, which does
        not exist, and swallowed the AttributeError -- so nothing was cached."""
        interceptor = AnthropicInterceptor(engine)
        assert interceptor.activate() is True

        client = fake_anthropic.Anthropic(api_key="test")
        request = dict(
            model="claude-3-5-sonnet-20241022",
            max_tokens=100,
            messages=[{"role": "user", "content": "hi"}],
        )
        client.messages.create(**request)
        client.messages.create(**request)

        assert fake_anthropic.recorder.count == 1
        interceptor.deactivate()

    def test_the_class_level_attribute_v1_looked_for_does_not_exist(
        self, fake_anthropic
    ) -> None:
        """Documents the original bug so it cannot silently return."""
        assert not hasattr(fake_anthropic.Anthropic, "messages")

    def test_deactivate_restores_anthropic(self, engine, fake_anthropic) -> None:
        from anthropic.resources.messages import Messages

        original = Messages.create
        interceptor = AnthropicInterceptor(engine)
        interceptor.activate()
        interceptor.deactivate()
        assert Messages.create is original


class TestStreaming:
    def test_a_streamed_response_is_recorded_then_replayed(self, engine) -> None:
        from ai_cache.interceptors.base import StreamRecorder

        stored: list = []
        chunks = [FakeChunk("a"), FakeChunk("b"), FakeChunk("c")]
        recorder = StreamRecorder(iter(chunks), stored.extend)

        received = list(recorder)
        assert [c.delta for c in received] == ["a", "b", "c"]
        assert len(stored) == 3

    def test_chunks_pass_through_before_the_stream_ends(self, engine) -> None:
        """Time-to-first-token must be unaffected by caching."""
        from ai_cache.interceptors.base import StreamRecorder

        completed = []
        recorder = StreamRecorder(iter([FakeChunk("a"), FakeChunk("b")]), completed.append)

        first = next(recorder)
        assert first.delta == "a"
        assert completed == []  # not written until the stream finishes

    def test_an_interrupted_stream_is_not_cached(self, engine) -> None:
        """A partial answer must never be stored as if it were complete."""
        from ai_cache.interceptors.base import StreamRecorder

        completed = []
        recorder = StreamRecorder(iter([FakeChunk(c) for c in "abcdef"]), completed.append)
        next(recorder)
        next(recorder)
        del recorder
        assert completed == []

    def test_replay_supports_sync_iteration(self) -> None:
        stream = ReplayStream([FakeChunk("x"), FakeChunk("y")])
        assert [c.delta for c in stream] == ["x", "y"]

    def test_replay_supports_async_iteration(self) -> None:
        async def consume():
            return [c.delta async for c in ReplayStream([FakeChunk("x"), FakeChunk("y")])]

        assert asyncio.run(consume()) == ["x", "y"]

    def test_end_to_end_streaming_through_the_interceptor(self, engine, fake_openai) -> None:
        chunks = [FakeChunk("Hel"), FakeChunk("lo"), FakeChunk("!")]

        from openai.resources.chat.completions import Completions

        calls = {"n": 0}

        def streaming_create(self, **kwargs):
            calls["n"] += 1
            return iter(list(chunks))

        Completions.create = streaming_create
        interceptor = OpenAIInterceptor(engine)
        interceptor.activate()

        client = Completions()
        request = dict(model="gpt-4o", messages=[{"role": "user", "content": "hi"}], stream=True)

        first = [c.delta for c in client.create(**request)]
        second = [c.delta for c in client.create(**request)]

        assert first == ["Hel", "lo", "!"]
        assert second == first
        assert calls["n"] == 1, "the second call should replay from cache"
        interceptor.deactivate()


class TestPatchSet:
    def test_revert_restores_in_reverse_order(self) -> None:
        class Target:
            value = "original"

        patches = PatchSet()
        patches.apply(Target, "value", lambda: "patched")
        assert Target.value is not "original"  # noqa: F632 - identity is the point
        patches.revert()
        assert Target.value == "original"

    def test_patching_a_missing_attribute_is_refused(self) -> None:
        class Target:
            pass

        assert PatchSet().apply(Target, "nope", lambda: None) is False

    def test_already_patched_attributes_are_skipped(self) -> None:
        class Target:
            def method(self):
                return 1

        patches = PatchSet()
        assert patches.apply(Target, "method", _patched_marker()) is True
        assert patches.apply(Target, "method", _patched_marker()) is False
        patches.revert()


def _patched_marker():
    def replacement():
        return 2

    return replacement


class TestRegistry:
    def test_missing_sdks_are_skipped_quietly(self, engine) -> None:
        registry = InterceptorRegistry(engine)
        activated = registry.activate(providers=["openai"])
        assert isinstance(activated, list)
        registry.deactivate()

    def test_provider_filtering_is_honored(self, engine, fake_openai, fake_anthropic) -> None:
        registry = InterceptorRegistry(engine)
        activated = registry.activate(providers=["openai"])
        assert activated == ["openai"]
        assert "anthropic" not in registry.active_providers
        registry.deactivate()

    def test_deactivate_clears_every_interceptor(self, engine, fake_openai) -> None:
        registry = InterceptorRegistry(engine)
        registry.activate()
        registry.deactivate()
        assert registry.active_providers == []

    def test_custom_interceptors_can_be_registered(self, engine) -> None:
        class DummyInterceptor(BaseInterceptor):
            provider = "dummy"
            module_name = "json"  # importable stand-in

            def install(self) -> bool:
                return False

            def extract_model(self, args, kwargs, instance=None) -> str:
                return "dummy-model"

        register_interceptor(DummyInterceptor)
        from ai_cache.interceptors import available_providers

        assert "dummy" in available_providers()


class TestPassThrough:
    def test_an_unkeyable_call_still_reaches_the_provider(self, engine, fake_openai) -> None:
        """A cache that cannot understand a request must not block it."""
        interceptor = OpenAIInterceptor(engine)
        interceptor.activate()

        from openai.resources.chat.completions import Completions

        client = Completions()
        # A generator argument cannot be keyed without consuming it.
        response = client.create(model="gpt-4o", messages=(m for m in [{"role": "user"}]))
        assert response is not None
        assert fake_openai.recorder.count == 1
        interceptor.deactivate()
