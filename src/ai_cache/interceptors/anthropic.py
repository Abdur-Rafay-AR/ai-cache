"""Anthropic interceptor.

The v0.1 implementation reached for ``anthropic.Anthropic.messages.create``.
That attribute does not exist: ``messages`` is an instance attribute built in
``Anthropic.__init__``, not a class attribute, so the lookup raised
``AttributeError`` -- which a bare ``except Exception: pass`` then discarded.
Caching never activated, and nothing said so.

The fix is to patch ``anthropic.resources.messages.Messages.create``, the class
where the method is actually defined. The module layout moved between SDK
releases (``resources.messages`` became ``resources.messages.messages``), so
several candidate paths are probed.

Also covers the token-counting endpoint, which is pure and cheap to cache, and
the legacy text-completions API.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..observability import logger
from .base import BaseInterceptor

__all__ = ["AnthropicInterceptor"]


def _resolve(root: Any, path: str) -> Optional[Any]:
    node = root
    for part in path.split("."):
        node = getattr(node, part, None)
        if node is None:
            return None
    return node


class AnthropicInterceptor(BaseInterceptor):
    """Caches Anthropic Messages API calls."""

    provider = "anthropic"
    module_name = "anthropic"

    #: Ordered candidates per logical target; the first that resolves wins, so
    #: one interceptor spans several SDK layouts without version pinning.
    TARGETS = (
        (
            ("resources.messages.messages.Messages", "resources.messages.Messages"),
            "create",
            False,
        ),
        (
            (
                "resources.messages.messages.AsyncMessages",
                "resources.messages.AsyncMessages",
            ),
            "create",
            True,
        ),
        (
            ("resources.messages.messages.Messages", "resources.messages.Messages"),
            "count_tokens",
            False,
        ),
        (
            (
                "resources.messages.messages.AsyncMessages",
                "resources.messages.AsyncMessages",
            ),
            "count_tokens",
            True,
        ),
        (("resources.completions.Completions",), "create", False),
        (("resources.completions.AsyncCompletions",), "create", True),
    )

    def install(self) -> bool:
        import anthropic

        patched = 0
        seen: set = set()
        for paths, method, is_async in self.TARGETS:
            owner = next(
                (o for o in (_resolve(anthropic, p) for p in paths) if o is not None), None
            )
            if owner is None:
                continue
            identity = (id(owner), method)
            if identity in seen:
                continue
            seen.add(identity)

            original = getattr(owner, method, None)
            if original is None:
                continue
            wrapper = self.wrap_async(original) if is_async else self.wrap_sync(original)
            if self.patches.apply(owner, method, wrapper):
                patched += 1

        if not patched:
            logger.warning(
                "The anthropic package is installed but its Messages resource was not "
                "found (version %s). Anthropic calls will not be cached.",
                getattr(anthropic, "__version__", "unknown"),
            )
        return patched > 0

    def extract_model(self, args: tuple, kwargs: dict, instance: Any = None) -> str:
        model = kwargs.get("model")
        if isinstance(model, str) and model:
            return model
        for value in args:
            if isinstance(value, str) and value:
                return value
        return "unknown"

    def extract_request(self, args: tuple, kwargs: dict, instance: Any = None) -> Dict[str, Any]:
        request = dict(kwargs)
        request.pop("model", None)
        if args:
            request["__positional__"] = list(args)
        return request

    @staticmethod
    def is_streaming(kwargs: dict) -> bool:
        # The SDK also exposes ``client.messages.stream(...)``, a context manager
        # that sets stream=True internally; both paths land here.
        return bool(kwargs.get("stream", False))
