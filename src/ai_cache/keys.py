"""Request canonicalization and cache-key derivation.

The correctness of a cache lives or dies on its key function. Two requests that
would produce interchangeable responses must hash the same, and two that would
not must never collide. That is harder than hashing ``json.dumps(kwargs)``:

* SDKs accept the same logical request in several shapes (a string prompt vs. a
  one-element message list; a Pydantic model vs. a dict; a tuple vs. a list).
* Many parameters have no effect on the response body (``timeout``,
  ``extra_headers``, ``user``, streaming callbacks, request IDs).
* Some parameters *look* irrelevant but are not (``seed``, ``response_format``,
  ``tools``, ``system``).
* Requests can carry non-JSON values (enums, ``NOT_GIVEN`` sentinels, bytes,
  file handles) that must either normalize deterministically or be refused.

This module centralizes those rules so every interceptor derives keys the same
way, and so the rules can be unit-tested in isolation from any provider SDK.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass, field, is_dataclass, asdict
from enum import Enum
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .errors import SerializationError

__all__ = [
    "KeyBuilder",
    "canonicalize",
    "VOLATILE_PARAMS",
    "NON_DETERMINISTIC_PARAMS",
    "prompt_excerpt",
]

#: Parameters that never change the content of a response and must be excluded
#: from the key, or otherwise identical requests would miss on transport noise.
VOLATILE_PARAMS: Set[str] = {
    "api_key",
    "auth_token",
    "authorization",
    "client",
    "extra_body",
    "extra_headers",
    "extra_query",
    "headers",
    "http_client",
    "idempotency_key",
    "metadata",
    "organization",
    "project",
    "request_id",
    "request_timeout",
    "seed_generator",
    "stream_options",
    "timeout",
    "trace_id",
    "user",
    "user_agent",
}

#: Parameters whose presence implies the provider may legitimately return a
#: different body for an identical request. Used by the determinism heuristic.
NON_DETERMINISTIC_PARAMS: Set[str] = {"temperature", "top_p", "top_k", "n", "best_of"}

_SENTINEL_REPR = {"NOT_GIVEN", "NotGiven", "Omit", "OMIT"}

_MAX_EXCERPT = 240


def _is_sentinel(value: Any) -> bool:
    """Detect SDK "argument not supplied" sentinels (openai's ``NOT_GIVEN`` et al.).

    These appear as default values throughout provider SDKs. Treating them as
    real values would fragment the cache, because ``create(model=m)`` and
    ``create(model=m, top_p=NOT_GIVEN)`` describe the same request.
    """
    if value is None:
        return False
    cls_name = type(value).__name__
    if cls_name in _SENTINEL_REPR:
        return True
    return repr(value) in _SENTINEL_REPR


def canonicalize(value: Any, *, _depth: int = 0) -> Any:
    """Recursively reduce ``value`` to a deterministic, JSON-safe structure.

    Ordering is preserved where it is semantically meaningful (message lists,
    tool-call sequences) and normalized where it is not (mapping keys are
    sorted at serialization time). Unknown objects are reduced through the
    richest interface they expose, falling back to a typed repr so that two
    distinct opaque objects never silently share a key.
    """
    if _depth > 64:
        raise SerializationError("Request nesting exceeded 64 levels; refusing to key it.")

    if value is None or isinstance(value, (bool, int, str)):
        return value

    if isinstance(value, float):
        # -0.0 and 0.0 compare equal but repr differently; normalize. Integral
        # floats collapse to int so 1.0 and 1 share a key, matching how every
        # provider coerces them on the wire.
        if value == 0.0:
            return 0.0
        if value.is_integer() and abs(value) < 2**53:
            return int(value)
        return value

    if isinstance(value, (bytes, bytearray)):
        return {"__bytes__": base64.b64encode(bytes(value)).decode("ascii")}

    if isinstance(value, Enum):
        return canonicalize(value.value, _depth=_depth + 1)

    if isinstance(value, Mapping):
        return {
            str(k): canonicalize(v, _depth=_depth + 1)
            for k, v in value.items()
            if not _is_sentinel(v)
        }

    # Pydantic v2, then v1. Provider SDKs return these for nested request parts.
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return canonicalize(dump(exclude_none=True), _depth=_depth + 1)
        except Exception:  # pragma: no cover - defensive, SDK-version dependent
            pass
    dict_fn = getattr(value, "dict", None)
    if callable(dict_fn) and hasattr(value, "__fields__"):
        try:
            return canonicalize(dict_fn(), _depth=_depth + 1)
        except Exception:  # pragma: no cover
            pass

    if is_dataclass(value) and not isinstance(value, type):
        return canonicalize(asdict(value), _depth=_depth + 1)

    if isinstance(value, (set, frozenset)):
        # Sets are unordered, so sort their canonical forms for stability.
        items = [canonicalize(v, _depth=_depth + 1) for v in value]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, default=str))

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [canonicalize(v, _depth=_depth + 1) for v in value]

    if isinstance(value, Iterable) and not hasattr(value, "__len__"):
        # A bare generator would be consumed by hashing it, silently breaking
        # the caller's request. Refuse rather than corrupt.
        raise SerializationError(
            f"Cannot build a cache key from a consumable iterator ({type(value).__name__}). "
            "Materialize it into a list before calling the provider."
        )

    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            return canonicalize(to_dict(), _depth=_depth + 1)
        except Exception:  # pragma: no cover
            pass

    if hasattr(value, "__dict__") and vars(value):
        return canonicalize(
            {"__type__": type(value).__name__, **vars(value)}, _depth=_depth + 1
        )

    return {"__repr__": f"{type(value).__module__}.{type(value).__name__}:{value!r}"}


def prompt_excerpt(request: Mapping[str, Any], limit: int = _MAX_EXCERPT) -> str:
    """Extract a short human-readable summary of a request for CLI inspection.

    Purely cosmetic — never feeds the key — so it is free to be lossy.
    """
    text: Optional[str] = None
    messages = request.get("messages") or request.get("contents")
    if isinstance(messages, Sequence) and not isinstance(messages, str):
        for message in reversed(list(messages)):
            content = message.get("content") if isinstance(message, Mapping) else None
            if isinstance(content, str) and content.strip():
                text = content
                break
            if isinstance(content, Sequence) and not isinstance(content, str):
                for part in content:
                    if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                        text = part["text"]
                        break
            if text:
                break
    if text is None:
        for candidate in ("prompt", "input", "content", "query"):
            value = request.get(candidate)
            if isinstance(value, str) and value.strip():
                text = value
                break
    if text is None:
        text = json.dumps(request, sort_keys=True, default=str)

    collapsed = " ".join(text.split())
    return collapsed[:limit] + ("…" if len(collapsed) > limit else "")


@dataclass
class KeyBuilder:
    """Derives stable cache keys from provider request parameters.

    Parameters
    ----------
    version:
        Bumped whenever the keying rules change in a way that would make old
        entries wrong. It is mixed into every key, so an upgrade transparently
        invalidates stale entries instead of serving mismatched payloads.
    ignore:
        Extra parameter names to drop, on top of :data:`VOLATILE_PARAMS`.
    include_only:
        When set, *only* these parameters contribute to the key. Useful for
        deliberately coarse caching (e.g. ignore ``max_tokens`` variation).
    """

    version: int = 2
    ignore: Set[str] = field(default_factory=set)
    include_only: Optional[Set[str]] = None
    namespace: str = "default"

    def normalize(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        """Filter and canonicalize raw call kwargs into the keyable subset."""
        dropped = VOLATILE_PARAMS | self.ignore
        normalized: Dict[str, Any] = {}

        for name, value in request.items():
            if name in dropped:
                continue
            if self.include_only is not None and name not in self.include_only:
                continue
            if value is None or _is_sentinel(value):
                # An explicitly-None optional is indistinguishable from an
                # omitted one for every provider we support, so collapse them.
                continue
            if callable(value) and not isinstance(value, type):
                # Callbacks (streaming handlers, retry hooks) do not affect the
                # response body but do have unstable identities.
                continue
            normalized[name] = canonicalize(value)

        return normalized

    def build(
        self,
        provider: str,
        model: str,
        request: Mapping[str, Any],
        *,
        namespace: Optional[str] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Return the hex cache key for a request.

        ``extra`` lets callers bind additional discriminators into the key --
        a tenant id, a prompt-template version, a git SHA -- without those
        values leaking into the provider call.
        """
        normalized = self.normalize(request)
        document = {
            "v": self.version,
            "namespace": namespace or self.namespace,
            "provider": provider,
            "model": model,
            "request": normalized,
        }
        if extra:
            document["extra"] = canonicalize(dict(extra))

        encoded = json.dumps(
            document,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def explain(
        self, provider: str, model: str, request: Mapping[str, Any]
    ) -> Tuple[str, Dict[str, Any]]:
        """Return ``(key, normalized_request)`` for debugging cache misses.

        Exposed through ``ai-cache explain`` so users can see exactly which
        parameter differed between two requests they expected to share a key.
        """
        return self.build(provider, model, request), self.normalize(request)

    @staticmethod
    def is_deterministic(request: Mapping[str, Any]) -> bool:
        """Heuristic: would this request plausibly return the same body twice?

        A request is treated as deterministic when sampling is pinned off
        (``temperature`` of 0, or ``top_p`` of 0) or when a ``seed`` is
        supplied. Callers use this to decide whether caching a response is
        honest or whether it would mask intentional variety.
        """
        if request.get("seed") is not None and not _is_sentinel(request.get("seed")):
            return True
        temperature = request.get("temperature")
        if temperature is not None and not _is_sentinel(temperature):
            try:
                if float(temperature) == 0.0:
                    return True
            except (TypeError, ValueError):
                pass
        top_p = request.get("top_p")
        if top_p is not None and not _is_sentinel(top_p):
            try:
                if float(top_p) == 0.0:
                    return True
            except (TypeError, ValueError):
                pass
        # Anything else -- including omitting sampling parameters entirely, which
        # leaves provider defaults of non-zero temperature -- may vary run to run.
        return False

    @staticmethod
    def sampling_summary(request: Mapping[str, Any]) -> Dict[str, Any]:
        """The sampling knobs actually present, for diagnostics and warnings."""
        return {
            k: request[k]
            for k in sorted(NON_DETERMINISTIC_PARAMS | {"seed"})
            if k in request and request[k] is not None and not _is_sentinel(request[k])
        }


def key_for(provider: str, model: str, request: Mapping[str, Any]) -> str:
    """Module-level convenience wrapper around a default :class:`KeyBuilder`."""
    return KeyBuilder().build(provider, model, request)
