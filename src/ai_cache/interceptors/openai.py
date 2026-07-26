"""OpenAI interceptor.

Covers the modern client (``openai>=1.0``) for chat completions, the Responses
API, legacy text completions, and embeddings -- sync and async variants of each
-- plus the pre-1.0 module-level ``openai.ChatCompletion`` API.

Patching targets the resource *classes* under ``openai.resources``, which is
where the SDK actually defines ``create``. Every client instance shares those
classes, so a single patch covers clients built before and after ``enable()``,
including ones constructed inside third-party libraries such as LangChain or
LlamaIndex.

Any OpenAI-compatible endpoint (Azure OpenAI, Together, Groq, OpenRouter,
vLLM, Ollama's compatibility layer) routes through the same classes and is
therefore cached automatically.
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, List, Optional

from ..observability import logger
from .base import BaseInterceptor

__all__ = ["OpenAIInterceptor"]


def _resolve(root: Any, path: str) -> Optional[Any]:
    """Walk a dotted attribute path, returning ``None`` if any hop is missing.

    SDKs reorganize their internals between releases; resolving defensively lets
    one interceptor support a range of versions instead of pinning one.
    """
    node = root
    for part in path.split("."):
        node = getattr(node, part, None)
        if node is None:
            return None
    return node


class OpenAIInterceptor(BaseInterceptor):
    """Caches OpenAI and OpenAI-compatible API calls."""

    provider = "openai"
    module_name = "openai"

    #: ``(dotted path to the resource class, method name, is_async)``.
    TARGETS = (
        ("resources.chat.completions.Completions", "create", False),
        ("resources.chat.completions.AsyncCompletions", "create", True),
        ("resources.completions.Completions", "create", False),
        ("resources.completions.AsyncCompletions", "create", True),
        ("resources.embeddings.Embeddings", "create", False),
        ("resources.embeddings.AsyncEmbeddings", "create", True),
        ("resources.responses.Responses", "create", False),
        ("resources.responses.AsyncResponses", "create", True),
    )

    def install(self) -> bool:
        import openai

        patched = 0
        for path, method, is_async in self.TARGETS:
            owner = _resolve(openai, path)
            if owner is None:
                continue
            original = getattr(owner, method, None)
            if original is None:
                continue
            wrapper = (
                self.wrap_async(original) if is_async else self.wrap_sync(original)
            )
            if self.patches.apply(owner, method, wrapper):
                patched += 1

        patched += self._install_legacy(openai)

        if not patched:
            logger.warning(
                "The openai package is installed but no known API surface was found "
                "(version %s). OpenAI calls will not be cached.",
                getattr(openai, "__version__", "unknown"),
            )
        return patched > 0

    def _install_legacy(self, openai: Any) -> int:
        """Patch the pre-1.0 module-level API, when genuinely present.

        ``openai<1.0`` exposed ``openai.ChatCompletion.create`` as a classmethod
        with no instance argument, so those wrappers are built with
        ``instance_aware=False``.

        Detecting it needs care. openai>=1.0 still answers
        ``openai.ChatCompletion`` -- with an ``APIRemovedInV1Proxy`` whose
        ``__getattr__`` returns another proxy for *any* name, so a naive
        ``getattr(owner, "create", None)`` looks like a hit on every modern
        install. Patching that proxy would both fail and suppress the helpful
        "this API was removed in v1" error the SDK raises on use. Two guards:
        the modern resource namespace must be absent, and the symbol must be an
        actual class rather than a proxy instance.
        """
        if getattr(openai, "resources", None) is not None:
            return 0

        patched = 0
        for symbol in ("ChatCompletion", "Completion", "Embedding"):
            owner = getattr(openai, symbol, None)
            if owner is None or not inspect.isclass(owner):
                continue
            for method, is_async in (("create", False), ("acreate", True)):
                original = getattr(owner, method, None)
                if original is None:
                    continue
                wrapper = (
                    self.wrap_async(original, instance_aware=False)
                    if is_async
                    else self.wrap_sync(original, instance_aware=False)
                )
                if self.patches.apply(owner, method, wrapper):
                    patched += 1
        return patched

    def extract_model(self, args: tuple, kwargs: dict, instance: Any = None) -> str:
        model = kwargs.get("model")
        if isinstance(model, str) and model:
            return model
        # Positional model is accepted by the legacy API and by some wrappers.
        for value in args:
            if isinstance(value, str) and value:
                return value
        return "unknown"

    def extract_request(self, args: tuple, kwargs: dict, instance: Any = None) -> Dict[str, Any]:
        request = dict(kwargs)
        request.pop("model", None)  # Already part of the key's identity.
        if args:
            request["__positional__"] = list(args)
        return request
