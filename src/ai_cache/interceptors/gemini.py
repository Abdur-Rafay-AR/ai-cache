"""Google Gemini interceptor.

Two SDKs are in circulation and both are supported:

* ``google-generativeai`` (legacy), where calls go through
  ``GenerativeModel.generate_content``. The model name lives on the instance
  rather than in the call, so ``extract_model`` reads it from ``self``.
* ``google-genai`` (current), where calls go through ``Models.generate_content``
  and the model *is* a keyword argument.

The v0.1 implementation stringified the whole request (``str(content)``,
``str(generation_config)``) to build its key. That is fragile in both
directions: ``repr`` output for SDK objects frequently embeds memory addresses,
which never repeat and so never hit, while lists whose reprs collide would key
the same. Requests are now canonicalized structurally like every other provider.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..observability import logger
from .base import BaseInterceptor

__all__ = ["GeminiInterceptor"]


def _resolve(root: Any, path: str) -> Optional[Any]:
    node = root
    for part in path.split("."):
        node = getattr(node, part, None)
        if node is None:
            return None
    return node


class GeminiInterceptor(BaseInterceptor):
    """Caches Google Gemini calls across both official SDKs."""

    provider = "gemini"
    module_name = "google.generativeai"

    def activate(self) -> bool:
        """Succeed if *either* Gemini SDK is importable.

        The base implementation checks a single ``module_name``; Gemini needs a
        two-way check because the packages are independent and either may be
        the one installed.
        """
        if self._active:
            return True
        available = False
        for candidate in ("google.generativeai", "google.genai"):
            try:
                __import__(candidate)
                available = True
            except ImportError:
                continue
            except Exception as exc:  # pragma: no cover - broken installs
                logger.warning("Could not import %s: %s", candidate, exc)

        if not available:
            logger.debug("No Google Gemini SDK installed; skipping its interceptor")
            return False

        try:
            patched = self.install()
        except Exception as exc:
            logger.warning(
                "Failed to install the gemini interceptor (%s). Gemini calls will "
                "not be cached; please report this with your SDK version.",
                exc,
            )
            self.patches.revert()
            return False

        self._active = patched
        return patched

    def install(self) -> bool:
        patched = 0
        patched += self._install_legacy()
        patched += self._install_genai()

        if not patched:
            logger.warning(
                "A Google Gemini SDK is installed but no known API surface was found. "
                "Gemini calls will not be cached."
            )
        return patched > 0

    def _install_legacy(self) -> int:
        """Patch ``google.generativeai.GenerativeModel``."""
        try:
            from google.generativeai.generative_models import (  # type: ignore[import-not-found]
                GenerativeModel,
            )
        except ImportError:
            return 0

        patched = 0
        for method, is_async in (
            ("generate_content", False),
            ("generate_content_async", True),
            ("count_tokens", False),
        ):
            original = getattr(GenerativeModel, method, None)
            if original is None:
                continue
            wrapper = self.wrap_async(original) if is_async else self.wrap_sync(original)
            if self.patches.apply(GenerativeModel, method, wrapper):
                patched += 1
        return patched

    def _install_genai(self) -> int:
        """Patch the newer ``google.genai`` client."""
        try:
            import google.genai as genai  # type: ignore[import-not-found]
        except ImportError:
            return 0

        patched = 0
        targets = (
            ("models.Models", "generate_content", False),
            ("models.AsyncModels", "generate_content", True),
            ("models.Models", "embed_content", False),
            ("models.AsyncModels", "embed_content", True),
        )
        for path, method, is_async in targets:
            owner = _resolve(genai, path)
            if owner is None:
                continue
            original = getattr(owner, method, None)
            if original is None:
                continue
            wrapper = self.wrap_async(original) if is_async else self.wrap_sync(original)
            if self.patches.apply(owner, method, wrapper):
                patched += 1
        return patched

    def extract_model(self, args: tuple, kwargs: dict, instance: Any = None) -> str:
        model = kwargs.get("model")
        if isinstance(model, str) and model:
            return model
        # Legacy SDK: the model is bound to the GenerativeModel instance.
        for attribute in ("model_name", "_model_name", "model"):
            value = getattr(instance, attribute, None)
            if isinstance(value, str) and value:
                return value
        return "unknown"

    def extract_request(self, args: tuple, kwargs: dict, instance: Any = None) -> Dict[str, Any]:
        request = dict(kwargs)
        request.pop("model", None)
        if args:
            # The legacy SDK takes the prompt positionally:
            # model.generate_content("Explain quantum computing")
            request["contents"] = args[0] if len(args) == 1 else list(args)

        # System instructions live on the model object, not the call, but they
        # absolutely change the response -- so they must be part of the key.
        system = getattr(instance, "_system_instruction", None)
        if system is not None:
            request["__system_instruction__"] = system
        return request

    @staticmethod
    def is_streaming(kwargs: dict) -> bool:
        return bool(kwargs.get("stream", False))
