"""Provider interceptors and the registry that activates them.

Third-party providers can be added without modifying this package::

    from ai_cache.interceptors import BaseInterceptor, register_interceptor

    class CohereInterceptor(BaseInterceptor):
        provider = "cohere"
        module_name = "cohere"

        def install(self) -> bool:
            import cohere
            original = cohere.Client.chat
            return self.patches.apply(cohere.Client, "chat", self.wrap_sync(original))

        def extract_model(self, args, kwargs, instance=None) -> str:
            return kwargs.get("model", "unknown")

    register_interceptor(CohereInterceptor)
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Type

from ..engine import CacheEngine
from ..observability import logger
from .anthropic import AnthropicInterceptor
from .base import (
    AsyncStreamRecorder,
    BaseInterceptor,
    PatchSet,
    ReplayStream,
    StreamRecorder,
)
from .gemini import GeminiInterceptor
from .openai import OpenAIInterceptor

__all__ = [
    "AnthropicInterceptor",
    "AsyncStreamRecorder",
    "BaseInterceptor",
    "GeminiInterceptor",
    "InterceptorRegistry",
    "OpenAIInterceptor",
    "PatchSet",
    "ReplayStream",
    "StreamRecorder",
    "available_providers",
    "register_interceptor",
]

_REGISTRY: List[Type[BaseInterceptor]] = [
    OpenAIInterceptor,
    AnthropicInterceptor,
    GeminiInterceptor,
]


def register_interceptor(interceptor: Type[BaseInterceptor]) -> None:
    """Add a custom interceptor class, replacing any with the same provider."""
    if not (isinstance(interceptor, type) and issubclass(interceptor, BaseInterceptor)):
        raise TypeError("Interceptor must be a BaseInterceptor subclass")
    global _REGISTRY
    _REGISTRY = [c for c in _REGISTRY if c.provider != interceptor.provider]
    _REGISTRY.append(interceptor)


def available_providers() -> List[str]:
    """Provider names that have a registered interceptor."""
    return [cls.provider for cls in _REGISTRY]


class InterceptorRegistry:
    """Activates and deactivates the set of interceptors for one engine."""

    def __init__(self, engine: CacheEngine) -> None:
        self.engine = engine
        self._interceptors: List[BaseInterceptor] = []

    def activate(self, providers: Optional[Sequence[str]] = None) -> List[str]:
        """Patch every requested provider whose SDK is installed.

        Returns the providers actually patched. An empty result is normal when
        no provider SDK is installed, and is reported rather than hidden --
        silently caching nothing is the failure mode this library previously had.
        """
        allowed = {p.lower() for p in providers} if providers else None
        activated: List[str] = []

        for cls in _REGISTRY:
            if allowed is not None and cls.provider not in allowed:
                continue
            interceptor = cls(self.engine)
            if interceptor.activate():
                self._interceptors.append(interceptor)
                activated.append(cls.provider)

        if allowed:
            missing = allowed - set(available_providers())
            if missing:
                logger.warning(
                    "No interceptor is registered for: %s. Known providers: %s",
                    ", ".join(sorted(missing)),
                    ", ".join(available_providers()),
                )

        if not activated:
            logger.info(
                "Caching is enabled but no supported LLM SDK was found, so no calls "
                "will be intercepted. Install one of: openai, anthropic, "
                "google-generativeai."
            )
        return activated

    def deactivate(self) -> None:
        """Restore every patched SDK, newest interceptor first."""
        for interceptor in reversed(self._interceptors):
            try:
                interceptor.deactivate()
            except Exception:  # pragma: no cover - defensive
                logger.warning(
                    "Failed to deactivate the %s interceptor",
                    interceptor.provider,
                    exc_info=True,
                )
        self._interceptors.clear()

    @property
    def active_providers(self) -> List[str]:
        return [i.provider for i in self._interceptors if i.active]

    def __len__(self) -> int:
        return len(self._interceptors)
