"""Converting provider responses to storable data and back again.

This is the part the original implementation got most wrong. It rebuilt cached
responses with ``type("CachedResponse", (), cached_dict)()``, which creates a
*class* whose attributes are the dict keys. That fails in several ways at once:
keys that are not valid identifiers are unreachable, nested dicts stay dicts
instead of becoming objects, ``response["choices"]`` raises ``TypeError``, and
``isinstance(response, ChatCompletion)`` is false -- so any downstream code
doing real work with the response breaks precisely on a cache hit, which is the
one path users cannot easily debug.

The approach here:

1. **Serialize** through the richest interface the SDK object exposes
   (``model_dump`` for Pydantic v2, ``dict()`` for v1, ``to_dict()``, then
   dataclass and mapping fallbacks).
2. **Restore** by asking the *original class* to rebuild itself
   (``model_validate`` / ``parse_obj`` / ``construct``). A restored object is
   then indistinguishable from a live one -- same type, same attributes, same
   ``isinstance`` behavior.
3. **Fall back** to :class:`AttrDict` only when the real class is unavailable.
   That fallback still supports both attribute and item access, so it degrades
   gracefully instead of exploding.
"""

from __future__ import annotations

import datetime as _dt
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Type

from ._types import Usage
from .errors import SerializationError
from .observability import logger

__all__ = ["AttrDict", "serialize_response", "restore_response", "extract_usage"]


class AttrDict(Dict[str, Any]):
    """A dict that also answers attribute access, used as a last-resort shim.

    ``response.choices[0].message.content`` and ``response["choices"][0]``
    both work, because nested mappings and sequences are wrapped on the way out.

    Stored keys deliberately shadow ``dict``'s own methods. A response
    containing an ``items``, ``keys``, or ``get`` field is not hypothetical --
    list-style endpoints return exactly that -- and returning a bound method
    where the caller asked for their data would be a silent wrong answer. Use
    item access (``entry["items"]``) or the ``dict`` methods on a plain copy
    when you need the method instead.
    """

    def __getattribute__(self, name: str) -> Any:
        # Only public names can be shadowed; dunder and private lookups must
        # keep resolving normally or the object stops behaving like a dict.
        if not name.startswith("_"):
            try:
                return _wrap(dict.__getitem__(self, name))
            except KeyError:
                pass
        return object.__getattribute__(self, name)

    def __getattr__(self, item: str) -> Any:
        try:
            return _wrap(self[item])
        except KeyError as exc:
            raise AttributeError(
                f"{type(self).__name__} has no attribute {item!r}. "
                f"Available: {', '.join(sorted(self)) or '(empty)'}"
            ) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def __delattr__(self, item: str) -> None:
        try:
            del self[item]
        except KeyError as exc:  # pragma: no cover - mirrors __getattr__
            raise AttributeError(item) from exc

    def model_dump(self, *_args: Any, **_kwargs: Any) -> Dict[str, Any]:
        """Mimic the Pydantic v2 interface callers may rely on."""
        return dict(self)

    def dict(self, *_args: Any, **_kwargs: Any) -> Dict[str, Any]:
        """Mimic the Pydantic v1 interface."""
        return dict(self)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self)

    def json(self, **kwargs: Any) -> str:
        return json.dumps(self, default=str, **kwargs)


def _wrap(value: Any) -> Any:
    if isinstance(value, AttrDict):
        return value
    if isinstance(value, Mapping):
        return AttrDict({k: _wrap(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return [_wrap(v) for v in value]
    return value


def _json_safe(value: Any, _depth: int = 0) -> Any:
    """Reduce arbitrary SDK data to JSON-storable primitives."""
    if _depth > 64:
        raise SerializationError("Response nesting exceeded 64 levels")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (_dt.datetime, _dt.date)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(v, _depth + 1) for v in value]

    for method in ("model_dump", "to_dict", "dict"):
        fn = getattr(value, method, None)
        if callable(fn):
            try:
                return _json_safe(fn(), _depth + 1)
            except Exception:  # pragma: no cover - SDK-version dependent
                continue

    if hasattr(value, "__dict__"):
        return {
            str(k): _json_safe(v, _depth + 1)
            for k, v in vars(value).items()
            if not k.startswith("_")
        }
    return str(value)


def serialize_response(response: Any) -> Dict[str, Any]:
    """Convert a provider response into a JSON-storable envelope.

    The envelope records the response's fully-qualified class so
    :func:`restore_response` can rebuild the exact type later, without the
    cache having to know anything provider-specific.
    """
    cls = type(response)
    body = _json_safe(response)

    if not isinstance(body, dict):
        body = {"__value__": body}

    return {
        "__ai_cache_version__": 1,
        "__class__": f"{cls.__module__}:{cls.__qualname__}",
        "data": body,
    }


def _import_class(path: str) -> Optional[Type[Any]]:
    """Resolve ``"module:QualName"`` back to a class, or ``None``."""
    if ":" not in path:
        return None
    module_name, qualname = path.split(":", 1)
    try:
        module = __import__(module_name, fromlist=["_"])
    except Exception:
        return None
    obj: Any = module
    for part in qualname.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj if isinstance(obj, type) else None


def restore_response(envelope: Any) -> Any:
    """Rebuild a provider response object from its stored envelope.

    Returns the original SDK type when it can be reconstructed, so that
    downstream ``isinstance`` checks, ``.model_dump()`` calls, and typed
    attribute access behave identically on a hit and a miss.
    """
    if not isinstance(envelope, Mapping) or "__ai_cache_version__" not in envelope:
        # Payload written by an older version, or a plain value.
        return _wrap(envelope)

    data = envelope.get("data") or {}
    if isinstance(data, Mapping) and set(data) == {"__value__"}:
        return data["__value__"]

    class_path = envelope.get("__class__", "")
    cls = _import_class(class_path)
    if cls is not None and not _is_plain_container(cls):
        restored = _reconstruct(cls, data)
        if restored is not None:
            return restored
        logger.debug("Could not reconstruct %s; serving dict-like response", class_path)

    return _wrap(data)


def _is_plain_container(cls: Type[Any]) -> bool:
    """Whether ``cls`` is a builtin mapping type we should not rebuild verbatim.

    A response that was already a plain ``dict`` round-trips through
    :class:`AttrDict` instead, so that ``response.choices[0]`` keeps working on
    a hit exactly as it did before caching was introduced. Rebuilding it as a
    bare ``dict`` would technically be faithful and practically a regression.
    """
    return cls in (dict, list, tuple, set) or cls.__module__ == "builtins"


def _reconstruct(cls: Type[Any], data: Mapping[str, Any]) -> Any:
    """Try every known way of rebuilding ``cls`` from a plain mapping."""
    payload = dict(data)

    # Pydantic v2.
    validate = getattr(cls, "model_validate", None)
    if callable(validate):
        try:
            return validate(payload)
        except Exception:
            # Validation can fail when the SDK tightened its schema between
            # the write and the read. Fall through to a non-validating build.
            construct = getattr(cls, "model_construct", None)
            if callable(construct):
                try:
                    return construct(**payload)
                except Exception:
                    pass

    # Pydantic v1.
    parse_obj = getattr(cls, "parse_obj", None)
    if callable(parse_obj):
        try:
            return parse_obj(payload)
        except Exception:
            pass

    # Plain constructors and dataclasses.
    for factory_name in ("from_dict", "model_construct", "construct"):
        factory = getattr(cls, factory_name, None)
        if callable(factory):
            try:
                return factory(payload)
            except Exception:
                continue
    try:
        return cls(**payload)
    except Exception:
        return None


# --------------------------------------------------------------------- usage

_USAGE_ALIASES = {
    "prompt_tokens": ("prompt_tokens", "input_tokens", "prompt_token_count"),
    "completion_tokens": (
        "completion_tokens",
        "output_tokens",
        "candidates_token_count",
    ),
    "total_tokens": ("total_tokens", "total_token_count"),
}


def extract_usage(payload: Any) -> Usage:
    """Pull token counts out of a response, whatever the provider calls them.

    OpenAI reports ``prompt_tokens``/``completion_tokens``, Anthropic uses
    ``input_tokens``/``output_tokens``, and Gemini nests
    ``usage_metadata.prompt_token_count``. Normalizing here means pricing and
    statistics never need provider-specific branches.
    """
    container = _find_usage_container(payload)
    if container is None:
        return Usage()

    values: Dict[str, Optional[int]] = {}
    for canonical, aliases in _USAGE_ALIASES.items():
        for alias in aliases:
            raw = container.get(alias)
            if isinstance(raw, (int, float)):
                values[canonical] = int(raw)
                break
    return Usage(**values)


def _find_usage_container(payload: Any, _depth: int = 0) -> Optional[Mapping[str, Any]]:
    """Locate the mapping that holds token counts, searching shallowly."""
    if _depth > 4 or payload is None:
        return None
    if not isinstance(payload, Mapping):
        payload = _json_safe(payload)
        if not isinstance(payload, Mapping):
            return None

    for name in ("usage", "usage_metadata", "usageMetadata", "token_usage"):
        candidate = payload.get(name)
        if isinstance(candidate, Mapping):
            return candidate

    # Envelopes wrap the real body under "data".
    nested = payload.get("data")
    if isinstance(nested, Mapping):
        return _find_usage_container(nested, _depth + 1)

    # Some responses report counts at the top level.
    if any(alias in payload for aliases in _USAGE_ALIASES.values() for alias in aliases):
        return payload
    return None
