"""Shared fixtures.

Tests never touch a real provider. Fake SDK modules are installed into
``sys.modules`` so the interceptors can be exercised end to end -- patching,
keying, hits, streaming, unpatching -- with no network, no API key, and no
dependency on which SDK versions happen to be installed.
"""

from __future__ import annotations

import sys
import types
from typing import Any, Dict, Iterator, List

import pytest

sys.path.insert(0, "src")

from ai_cache.config import CacheConfig  # noqa: E402
from ai_cache.engine import CacheEngine  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_global_state() -> Iterator[None]:
    """Guarantee no test leaves the process-wide cache enabled.

    Interceptors mutate imported SDK classes. A test that failed midway
    without this would leave those classes patched and silently corrupt every
    later test in the session.
    """
    import ai_cache

    yield
    if ai_cache.is_enabled():
        ai_cache.disable()


@pytest.fixture
def config(tmp_path) -> CacheConfig:
    return CacheConfig(cache_dir=tmp_path / "cache", backend="sqlite")


@pytest.fixture
def engine(config: CacheConfig) -> Iterator[CacheEngine]:
    instance = CacheEngine(config)
    yield instance
    instance.close()


@pytest.fixture
def memory_engine() -> Iterator[CacheEngine]:
    instance = CacheEngine(CacheConfig(backend="memory"))
    yield instance
    instance.close()


# --------------------------------------------------------------- fake SDKs


class FakeUsage:
    def __init__(self, prompt_tokens: int = 10, completion_tokens: int = 20) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = prompt_tokens + completion_tokens

    def model_dump(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


class FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content
        self.role = "assistant"

    def model_dump(self) -> Dict[str, Any]:
        return {"content": self.content, "role": self.role}


class FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = FakeMessage(content)
        self.index = 0
        self.finish_reason = "stop"

    def model_dump(self) -> Dict[str, Any]:
        return {
            "message": self.message.model_dump(),
            "index": self.index,
            "finish_reason": self.finish_reason,
        }


class FakeCompletion:
    """Stands in for ``openai.types.chat.ChatCompletion``."""

    def __init__(self, content: str = "hello", **kwargs: Any) -> None:
        self.id = kwargs.get("id", "chatcmpl-fake")
        self.model = kwargs.get("model", "gpt-4o")
        self.choices = kwargs.get("choices") or [FakeChoice(content)]
        self.usage = kwargs.get("usage") or FakeUsage()
        self.object = "chat.completion"

    def model_dump(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "model": self.model,
            "object": self.object,
            "choices": [c.model_dump() if hasattr(c, "model_dump") else c for c in self.choices],
            "usage": self.usage.model_dump() if hasattr(self.usage, "model_dump") else self.usage,
        }

    @classmethod
    def model_validate(cls, data: Dict[str, Any]) -> "FakeCompletion":
        instance = cls.__new__(cls)
        instance.id = data["id"]
        instance.model = data["model"]
        instance.object = data.get("object", "chat.completion")
        instance.choices = [
            FakeChoice(c["message"]["content"]) for c in data.get("choices", [])
        ]
        usage = data.get("usage") or {}
        instance.usage = FakeUsage(
            usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        )
        return instance


class FakeChunk:
    def __init__(self, text: str) -> None:
        self.delta = text

    def model_dump(self) -> Dict[str, Any]:
        return {"delta": self.delta}

    @classmethod
    def model_validate(cls, data: Dict[str, Any]) -> "FakeChunk":
        return cls(data["delta"])


class CallRecorder:
    """Counts how often the "provider" was actually reached."""

    def __init__(self, response_factory=None) -> None:
        self.calls: List[Dict[str, Any]] = []
        self._factory = response_factory or (lambda **kw: FakeCompletion())

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._factory(**kwargs)

    @property
    def count(self) -> int:
        return len(self.calls)


@pytest.fixture
def fake_openai(monkeypatch) -> Iterator[types.ModuleType]:
    """Install a minimal fake ``openai`` package with the real module layout.

    Mirroring ``openai.resources.chat.completions.Completions`` matters: the
    interceptor resolves that exact path, so a fake with a different shape
    would let a broken interceptor pass its tests.
    """
    recorder = CallRecorder()

    class Completions:
        def create(self, **kwargs: Any) -> FakeCompletion:
            return recorder(**kwargs)

    class AsyncCompletions:
        async def create(self, **kwargs: Any) -> FakeCompletion:
            return recorder(**kwargs)

    completions_module = types.ModuleType("openai.resources.chat.completions")
    completions_module.Completions = Completions
    completions_module.AsyncCompletions = AsyncCompletions

    chat_module = types.ModuleType("openai.resources.chat")
    chat_module.completions = completions_module

    resources_module = types.ModuleType("openai.resources")
    resources_module.chat = chat_module

    openai_module = types.ModuleType("openai")
    openai_module.resources = resources_module
    openai_module.__version__ = "1.0.0-fake"
    openai_module.recorder = recorder

    for name, module in {
        "openai": openai_module,
        "openai.resources": resources_module,
        "openai.resources.chat": chat_module,
        "openai.resources.chat.completions": completions_module,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    yield openai_module


@pytest.fixture
def fake_anthropic(monkeypatch) -> Iterator[types.ModuleType]:
    """Install a fake ``anthropic`` package.

    Deliberately reproduces the layout that broke v0.1: ``messages`` is an
    instance attribute built in ``__init__``, so ``Anthropic.messages`` does
    not exist at class level, and the resource class must be patched instead.
    """
    recorder = CallRecorder()

    class Messages:
        def create(self, **kwargs: Any) -> FakeCompletion:
            return recorder(**kwargs)

    class AsyncMessages:
        async def create(self, **kwargs: Any) -> FakeCompletion:
            return recorder(**kwargs)

    class Anthropic:
        def __init__(self, api_key: str = "test") -> None:
            self.messages = Messages()

    messages_module = types.ModuleType("anthropic.resources.messages")
    messages_module.Messages = Messages
    messages_module.AsyncMessages = AsyncMessages

    resources_module = types.ModuleType("anthropic.resources")
    resources_module.messages = messages_module

    anthropic_module = types.ModuleType("anthropic")
    anthropic_module.resources = resources_module
    anthropic_module.Anthropic = Anthropic
    anthropic_module.__version__ = "0.30.0-fake"
    anthropic_module.recorder = recorder

    for name, module in {
        "anthropic": anthropic_module,
        "anthropic.resources": resources_module,
        "anthropic.resources.messages": messages_module,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    yield anthropic_module
