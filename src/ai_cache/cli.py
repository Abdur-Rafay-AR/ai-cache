"""``ai-cache`` command-line interface.

A cache you cannot inspect is a cache you cannot trust. This CLI operates on
the same store the library writes, so you can answer -- from a shell, with no
Python -- what is cached, what it saved, why two requests you expected to share
an entry did not, and what to throw away.

    ai-cache stats                     # hit rate, tokens and dollars saved
    ai-cache ls --model gpt-4o         # what is stored
    ai-cache show <key>                # one entry in full
    ai-cache explain req.json          # why a request keyed the way it did
    ai-cache prune --older-than 7d     # reclaim space
    ai-cache export --output dump.jsonl

Written against argparse and the standard library only, so installing the CLI
costs nothing beyond the library itself.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence, TextIO

from . import __version__
from ._types import CacheEntry
from .config import CacheConfig, _parse_duration, _parse_size
from .engine import CacheEngine
from .errors import AICacheError

__all__ = ["main"]

# ----------------------------------------------------------------- formatting

_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_RED = "\033[31m"


class _Style:
    """Colorizes output, degrading to plain text when not attached to a TTY.

    Piping ``ai-cache stats`` into ``grep`` or a log file should not embed
    escape codes, and ``NO_COLOR`` is honored per the informal standard.
    """

    def __init__(self, stream: TextIO, force: Optional[bool] = None) -> None:
        import os

        if force is not None:
            self.enabled = force
        else:
            self.enabled = (
                hasattr(stream, "isatty") and stream.isatty() and "NO_COLOR" not in os.environ
            )

    def __call__(self, text: str, code: str) -> str:
        return f"{code}{text}{_RESET}" if self.enabled else text

    def bold(self, text: str) -> str:
        return self(text, _BOLD)

    def dim(self, text: str) -> str:
        return self(text, _DIM)

    def good(self, text: str) -> str:
        return self(text, _GREEN)

    def warn(self, text: str) -> str:
        return self(text, _YELLOW)

    def bad(self, text: str) -> str:
        return self(text, _RED)


def _human_bytes(count: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(count) < 1024 or unit == "TB":
            return f"{count:.0f} {unit}" if unit == "B" else f"{count:.1f} {unit}"
        count /= 1024
    return f"{count:.1f} TB"


def _usd(amount: float) -> str:
    """Format a dollar amount without rounding small savings away to zero.

    A cache that has saved $0.003 has genuinely saved something; printing
    "$0.00" reads as a failure and undersells early usage.
    """
    if amount == 0:
        return "$0.00"
    if abs(amount) < 0.01:
        return f"${amount:.4f}"
    return f"${amount:,.2f}"


def _human_age(seconds: float) -> str:
    for limit, unit, divisor in (
        (60, "s", 1),
        (3600, "m", 60),
        (86400, "h", 3600),
        (float("inf"), "d", 86400),
    ):
        if seconds < limit:
            return f"{seconds / divisor:.0f}{unit}"
    return f"{seconds / 86400:.0f}d"


def _table(rows: Sequence[Sequence[Any]], headers: Sequence[str], style: _Style) -> str:
    """Render a left-aligned text table sized to its content."""
    if not rows:
        return style.dim("  (nothing to show)")
    columns = [
        max(len(str(headers[i])), max(len(str(r[i])) for r in rows)) for i in range(len(headers))
    ]
    lines = [
        "  " + "  ".join(style.bold(str(h).ljust(columns[i])) for i, h in enumerate(headers)),
        "  " + "  ".join("-" * columns[i] for i in range(len(headers))),
    ]
    for row in rows:
        lines.append("  " + "  ".join(str(c).ljust(columns[i]) for i, c in enumerate(row)))
    return "\n".join(lines)


# ------------------------------------------------------------------- plumbing


def _engine_from_args(args: argparse.Namespace) -> CacheEngine:
    """Open the same store the library uses, without activating interceptors.

    The CLI never patches SDKs -- it is a reader and janitor for the store, so
    running it can never perturb a program that is concurrently using it.
    """
    config = CacheConfig.from_env(
        cache_dir=getattr(args, "cache_dir", None),
        backend=getattr(args, "backend", None),
        redis_url=getattr(args, "redis_url", None),
        namespace=getattr(args, "namespace", None),
    )
    return CacheEngine(config)


# -------------------------------------------------------------------- commands


def cmd_stats(args: argparse.Namespace, style: _Style) -> int:
    engine = _engine_from_args(args)
    stats = engine.get_stats()
    storage = stats.get("storage", {})

    if args.json:
        print(json.dumps(stats, indent=2, default=str))
        return 0
    if args.prometheus:
        print(engine.stats.to_prometheus())
        return 0

    print()
    print(style.bold("  ai-cache"), style.dim(f"v{__version__}"))
    print()
    print(f"  Backend       {storage.get('backend', 'unknown')}")
    if storage.get("path"):
        print(f"  Location      {storage['path']}")
    print(f"  Entries       {storage.get('entries', 0):,}")
    print(f"  Payload size  {_human_bytes(storage.get('size_bytes', 0))}")
    if storage.get("file_size_bytes"):
        print(f"  File size     {_human_bytes(storage['file_size_bytes'])}")

    by_model = storage.get("by_model") or []
    if by_model:
        print()
        print(style.bold("  Stored entries by model"))
        print()
        rows = [
            [
                m["provider"],
                m["model"],
                f"{m['entries']:,}",
                f"{m['hits']:,}",
                _human_bytes(m["size_bytes"]),
                _usd(m["saved_usd"]),
            ]
            for m in by_model[: args.limit]
        ]
        print(
            _table(
                rows,
                ["PROVIDER", "MODEL", "ENTRIES", "HITS", "SIZE", "SAVED"],
                style,
            )
        )
        total_saved = sum(m["saved_usd"] for m in by_model)
        total_hits = sum(m["hits"] for m in by_model)
        print()
        print(
            "  "
            + style.good(f"{total_hits:,} hits served, {_usd(total_saved)} saved")
            + style.dim("  (estimated from stored hit counts and list prices)")
        )

    unpriced = stats.get("models_without_pricing") or []
    if unpriced:
        print()
        print(
            style.warn("  No pricing data for: " + ", ".join(unpriced[:5]))
            + style.dim("  savings for these are counted as zero")
        )
        print(style.dim("  Add rates with AI_CACHE_PRICING_FILE or pricing.register()."))
    print()
    return 0


def cmd_ls(args: argparse.Namespace, style: _Style) -> int:
    engine = _engine_from_args(args)
    found = list(
        engine.backend.iter_entries(
            namespace=args.namespace,
            provider=args.provider,
            model=args.model,
            limit=args.limit,
        )
    )

    if args.json:
        print(json.dumps([e.to_dict() for e in found], indent=2, default=str))
        return 0

    now = time.time()
    rows = [
        [
            e.key[:12],
            e.provider,
            e.model[:28],
            _human_age(now - e.created_at),
            e.hits,
            _human_bytes(e.size_bytes),
            (e.prompt_digest or "")[:48],
        ]
        for e in found
    ]
    print()
    print(_table(rows, ["KEY", "PROVIDER", "MODEL", "AGE", "HITS", "SIZE", "PROMPT"], style))
    print()
    print(style.dim(f"  {len(found)} entr{'y' if len(found) == 1 else 'ies'}"))
    print()
    return 0


def cmd_show(args: argparse.Namespace, style: _Style) -> int:
    engine = _engine_from_args(args)

    entry = engine.backend.get(args.key, args.namespace or engine.config.namespace)
    if entry is None:
        # Accept an unambiguous key prefix, the way git accepts short SHAs.
        matches = [
            e
            for e in engine.backend.iter_entries(namespace=args.namespace, limit=None)
            if e.key.startswith(args.key)
        ]
        if len(matches) > 1:
            print(style.bad(f"Ambiguous key prefix {args.key!r}: {len(matches)} matches"))
            return 2
        entry = matches[0] if matches else None

    if entry is None:
        print(style.bad(f"No entry matching {args.key!r}"))
        return 1

    if args.json:
        print(json.dumps(entry.to_dict(), indent=2, default=str))
        return 0

    now = time.time()
    print()
    print(style.bold(f"  {entry.key}"))
    print()
    print(f"  Provider    {entry.provider}")
    print(f"  Model       {entry.model}")
    print(f"  Namespace   {entry.namespace}")
    print(f"  Created     {_human_age(now - entry.created_at)} ago")
    print(f"  Hits        {entry.hits}")
    print(f"  Size        {_human_bytes(entry.size_bytes)}")
    print(f"  Tokens      {entry.usage.known_total or 'not reported'}")
    print(f"  Value/hit   ${entry.cost_usd:.6f}")
    if entry.expires_at:
        remaining = entry.expires_at - now
        label = f"in {_human_age(remaining)}" if remaining > 0 else style.warn("expired")
        print(f"  Expires     {label}")
    if entry.tags:
        print(f"  Tags        {', '.join(entry.tags)}")
    if entry.prompt_digest:
        print()
        print(style.bold("  Prompt"))
        print(f"  {entry.prompt_digest}")
    print()
    print(style.bold("  Response"))
    body = json.dumps(entry.payload, indent=2, default=str)
    limit = 4000
    print("\n".join("  " + line for line in body[:limit].splitlines()))
    if len(body) > limit:
        print(style.dim(f"  ... truncated, {len(body) - limit} more characters"))
    print()
    return 0


def cmd_explain(args: argparse.Namespace, style: _Style) -> int:
    """Show the derived key and normalized request for a JSON request body.

    The tool for "why did these two calls not share a cache entry?" -- it
    prints exactly which parameters survived normalization and fed the hash.
    """
    engine = _engine_from_args(args)
    raw = (
        sys.stdin.read() if args.request == "-" else Path(args.request).read_text(encoding="utf-8")
    )
    try:
        request = json.loads(raw)
    except json.JSONDecodeError as exc:
        print(style.bad(f"Not valid JSON: {exc}"))
        return 2
    if not isinstance(request, dict):
        print(style.bad("Request must be a JSON object"))
        return 2

    model = request.pop("model", args.model or "unknown")
    key, normalized = engine.keys.explain(args.provider, model, request)
    dropped = sorted(set(request) - set(normalized))

    if args.json:
        print(
            json.dumps(
                {"key": key, "normalized": normalized, "dropped": dropped},
                indent=2,
                default=str,
            )
        )
        return 0

    print()
    print(style.bold("  Cache key"))
    print(f"  {key}")
    print()
    print(style.bold("  Parameters that determine the key"))
    print(
        "\n".join(
            f"  {k} = {json.dumps(v, default=str)[:100]}" for k, v in sorted(normalized.items())
        )
    )
    if dropped:
        print()
        print(style.bold("  Ignored (cannot change the response body)"))
        print("  " + ", ".join(dropped))

    existing = engine.backend.get(key, engine.config.namespace)
    print()
    if existing is not None:
        print("  " + style.good(f"HIT: stored {_human_age(time.time() - existing.created_at)} ago"))
    else:
        print("  " + style.warn("MISS: nothing stored under this key"))
    print()
    return 0


def cmd_clear(args: argparse.Namespace, style: _Style) -> int:
    engine = _engine_from_args(args)
    total = engine.backend.count(args.namespace)
    if total and not args.yes:
        target = f"namespace {args.namespace!r}" if args.namespace else "the entire cache"
        answer = input(f"Delete {total:,} entries from {target}? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("Aborted.")
            return 1
    removed = engine.clear(args.namespace)
    print(style.good(f"Removed {removed:,} entries."))
    return 0


def cmd_prune(args: argparse.Namespace, style: _Style) -> int:
    """Remove expired, aged-out, or over-limit entries and reclaim disk space."""
    engine = _engine_from_args(args)
    before_count = engine.backend.count()
    before_size = engine.backend.total_size()

    expired = engine.backend.purge_expired()
    aged = 0
    if args.older_than:
        seconds = _parse_duration(args.older_than)
        aged = engine.backend.invalidate(older_than=time.time() - (seconds or 0))

    evicted = 0
    if args.max_entries or args.max_size:
        evicted = engine.backend.enforce_limits(
            args.max_entries, _parse_size(args.max_size), args.eviction
        )

    vacuum = getattr(engine.backend, "vacuum", None)
    if callable(vacuum) and (expired or aged or evicted):
        vacuum()

    after_size = engine.backend.total_size()
    print()
    print(f"  Expired removed   {expired:,}")
    print(f"  Aged out removed  {aged:,}")
    print(f"  Evicted           {evicted:,}")
    print(f"  Entries           {before_count:,} -> {engine.backend.count():,}")
    print(
        "  Payload size      "
        + style.good(f"{_human_bytes(before_size)} -> {_human_bytes(after_size)}")
    )
    print()
    return 0


def cmd_invalidate(args: argparse.Namespace, style: _Style) -> int:
    engine = _engine_from_args(args)
    if not any([args.provider, args.model, args.tag, args.older_than]):
        print(style.bad("Refusing to invalidate everything; use `ai-cache clear` for that."))
        return 2
    removed = engine.invalidate(
        provider=args.provider,
        model=args.model,
        namespace=args.namespace,
        tag=args.tag,
        older_than=_parse_duration(args.older_than),
    )
    print(style.good(f"Invalidated {removed:,} entries."))
    return 0


def cmd_export(args: argparse.Namespace, style: _Style) -> int:
    """Write entries as JSON Lines, for sharing a warmed cache or archiving."""
    engine = _engine_from_args(args)
    written = 0

    # A plain `with open(...)` will not do: the destination is either a file we
    # own and must close, or stdout, which we must not. ExitStack closes only
    # what it opened, keeping both paths on one code path.
    with contextlib.ExitStack() as stack:
        stream: TextIO = (
            stack.enter_context(open(args.output, "w", encoding="utf-8"))
            if args.output
            else sys.stdout
        )
        for entry in engine.backend.iter_entries(
            namespace=args.namespace,
            provider=args.provider,
            model=args.model,
            limit=args.limit,
        ):
            stream.write(json.dumps(entry.to_dict(), default=str) + "\n")
            written += 1

    if args.output:
        print(style.good(f"Exported {written:,} entries to {args.output}"))
    return 0


def cmd_import(args: argparse.Namespace, style: _Style) -> int:
    """Load entries from a JSON Lines export, e.g. a cache warmed in CI."""
    engine = _engine_from_args(args)
    imported = skipped = 0
    with open(args.input, "r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                entry = CacheEntry.from_dict(json.loads(line))
            except (ValueError, KeyError) as exc:
                print(style.warn(f"  line {number}: skipped ({exc})"), file=sys.stderr)
                skipped += 1
                continue
            if args.namespace:
                entry.namespace = args.namespace
            if not args.overwrite and engine.backend.get(entry.key, entry.namespace):
                skipped += 1
                continue
            engine.backend.set(entry)
            imported += 1
    print(style.good(f"Imported {imported:,} entries") + style.dim(f", skipped {skipped:,}"))
    return 0


def cmd_config(args: argparse.Namespace, style: _Style) -> int:
    engine = _engine_from_args(args)
    described = engine.config.describe()
    if args.json:
        print(json.dumps(described, indent=2, default=str))
        return 0
    print()
    print(style.bold("  Effective configuration"))
    print()
    width = max(len(k) for k in described)
    for key, value in described.items():
        print(f"  {key.ljust(width)}  {value}")
    print()
    print(style.dim("  Override any of these with AI_CACHE_* environment variables."))
    print()
    return 0


# ---------------------------------------------------------------------- parser


def _global_options() -> argparse.ArgumentParser:
    """Options accepted both before and after the subcommand.

    Users reasonably type either ``ai-cache --json stats`` or
    ``ai-cache stats --json``; attaching this as a parent to every subparser
    makes both work instead of failing with an unhelpful argparse error.
    """
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--cache-dir", help="Cache directory (default: ~/.ai-cache)")
    shared.add_argument("--backend", choices=["sqlite", "memory", "redis"], help="Storage backend")
    shared.add_argument("--redis-url", help="Redis URL when --backend=redis")
    shared.add_argument("--namespace", help="Restrict the command to one namespace")
    shared.add_argument("--no-color", action="store_true", help="Disable colored output")
    return shared


def build_parser() -> argparse.ArgumentParser:
    shared = _global_options()
    parser = argparse.ArgumentParser(
        prog="ai-cache",
        description="Inspect and manage the ai-cache LLM response cache.",
        epilog="Documentation: https://github.com/Abdur-Rafay-AR/ai-cache",
        parents=[shared],
    )
    parser.add_argument("--version", action="version", version=f"ai-cache {__version__}")

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    def add(name: str, **kwargs: Any) -> argparse.ArgumentParser:
        return subparsers.add_parser(name, parents=[shared], **kwargs)

    p = add("stats", help="Show hit rate and estimated savings")
    p.add_argument("--json", action="store_true")
    p.add_argument("--prometheus", action="store_true", help="Prometheus exposition format")
    p.add_argument("--limit", type=int, default=15)
    p.set_defaults(func=cmd_stats)

    p = add("ls", help="List cached entries")
    p.add_argument("--provider")
    p.add_argument("--model")
    p.add_argument("--limit", type=int, default=25)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_ls)

    p = add("show", help="Show one entry in full")
    p.add_argument("key", help="Full key or an unambiguous prefix")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_show)

    p = add("explain", help="Show how a request maps to a cache key")
    p.add_argument("request", help="Path to a JSON request body, or - for stdin")
    p.add_argument("--provider", default="openai")
    p.add_argument("--model")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_explain)

    p = add("clear", help="Delete all entries")
    p.add_argument("-y", "--yes", action="store_true", help="Skip the confirmation")
    p.set_defaults(func=cmd_clear)

    p = add("prune", help="Remove expired and over-limit entries")
    p.add_argument("--older-than", help="Also remove entries older than this, e.g. 7d")
    p.add_argument("--max-entries", type=int)
    p.add_argument("--max-size", help="e.g. 500MB")
    p.add_argument("--eviction", default="lru", choices=["lru", "lfu", "fifo"])
    p.set_defaults(func=cmd_prune)

    p = add("invalidate", help="Delete entries matching filters")
    p.add_argument("--provider")
    p.add_argument("--model")
    p.add_argument("--tag")
    p.add_argument("--older-than")
    p.set_defaults(func=cmd_invalidate)

    p = add("export", help="Write entries as JSON Lines")
    p.add_argument("-o", "--output", help="Destination file (default: stdout)")
    p.add_argument("--provider")
    p.add_argument("--model")
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_export)

    p = add("import", help="Load entries from a JSON Lines file")
    p.add_argument("input")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_import)

    p = add("config", help="Show the effective configuration")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_config)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point. Returns a process exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if not getattr(args, "command", None):
        parser.print_help()
        return 0

    style = _Style(sys.stdout, force=False if args.no_color else None)
    try:
        return args.func(args, style)
    except AICacheError as exc:
        print(style.bad(f"error: {exc}"), file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(style.bad(f"error: {exc}"), file=sys.stderr)
        return 1
    except BrokenPipeError:  # pragma: no cover - `ai-cache ls | head`
        return 0
    except KeyboardInterrupt:  # pragma: no cover
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
