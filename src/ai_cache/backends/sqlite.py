"""Durable SQLite backend.

Design notes that matter in practice:

* **One connection per thread.** ``sqlite3`` connections are not safe to share
  across threads, and the original implementation's habit of opening a fresh
  connection per operation cost a file open on every cache hit. Connections are
  stashed in thread-local storage and reused.
* **WAL journaling.** Readers no longer block on a concurrent writer, so a
  worker pool sharing one cache file does not serialize on lookups. WAL also
  survives a hard process kill without corrupting the database.
* **Schema versioning.** ``user_version`` gates a migration ladder, so upgrading
  the library does not require users to delete their cache.
* **Eviction in SQL.** Selecting eviction candidates with ``ORDER BY ... LIMIT``
  keeps the working set out of Python memory even for very large caches.
"""

from __future__ import annotations

import json
import sqlite3
import struct
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from .._types import CacheEntry, Usage
from ..errors import BackendError
from .base import CacheBackend

__all__ = ["SQLiteBackend", "SCHEMA_VERSION"]

SCHEMA_VERSION = 2

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS entries (
    key           TEXT    NOT NULL,
    namespace     TEXT    NOT NULL DEFAULT 'default',
    provider      TEXT    NOT NULL,
    model         TEXT    NOT NULL,
    payload       TEXT    NOT NULL,
    created_at    REAL    NOT NULL,
    accessed_at   REAL    NOT NULL,
    expires_at    REAL,
    hits          INTEGER NOT NULL DEFAULT 0,
    size_bytes    INTEGER NOT NULL DEFAULT 0,
    cost_usd      REAL    NOT NULL DEFAULT 0,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens  INTEGER,
    tags          TEXT    NOT NULL DEFAULT '[]',
    embedding     BLOB,
    prompt_digest TEXT,
    PRIMARY KEY (namespace, key)
);
CREATE INDEX IF NOT EXISTS idx_entries_expires  ON entries(expires_at);
CREATE INDEX IF NOT EXISTS idx_entries_accessed ON entries(accessed_at);
CREATE INDEX IF NOT EXISTS idx_entries_created  ON entries(created_at);
CREATE INDEX IF NOT EXISTS idx_entries_lookup   ON entries(namespace, provider, model);
"""

_COLUMNS = (
    "key, namespace, provider, model, payload, created_at, accessed_at, expires_at, "
    "hits, size_bytes, cost_usd, prompt_tokens, completion_tokens, total_tokens, "
    "tags, embedding, prompt_digest"
)


def _pack_embedding(vector: Optional[Sequence[float]]) -> Optional[bytes]:
    """Store embeddings as a packed float32 blob rather than JSON.

    A 1536-dimension vector is ~6 KB packed versus ~30 KB as JSON text, and
    unpacking is an order of magnitude faster -- which matters because semantic
    lookup unpacks every candidate on every miss.
    """
    if not vector:
        return None
    return struct.pack(f"<{len(vector)}f", *vector)


def _unpack_embedding(blob: Optional[bytes]) -> Optional[List[float]]:
    if not blob:
        return None
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob[: count * 4]))


class SQLiteBackend(CacheBackend):
    """Persistent single-file cache store."""

    name = "sqlite"

    def __init__(
        self,
        path: "str | Path",
        *,
        timeout: float = 15.0,
        synchronous: str = "NORMAL",
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._timeout = timeout
        self._synchronous = synchronous
        self._local = threading.local()
        self._write_lock = threading.Lock()
        self._closed = False
        self._init_schema()

    # ------------------------------------------------------------ connections

    @property
    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            if self._closed:
                raise BackendError("Backend is closed")
            conn = sqlite3.connect(
                str(self.path), timeout=self._timeout, isolation_level=None
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(f"PRAGMA synchronous={self._synchronous}")
            conn.execute("PRAGMA foreign_keys=ON")
            # Give SQLite a real page cache; the default 2 MB makes large
            # scans (semantic search, stats) needlessly IO-bound.
            conn.execute("PRAGMA cache_size=-16000")
            self._local.conn = conn
        return conn

    def _init_schema(self) -> None:
        with self._write_lock:
            conn = self._conn
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            conn.executescript(_CREATE_SQL)
            if version < SCHEMA_VERSION:
                self._migrate(conn, version)
                conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def _migrate(self, conn: sqlite3.Connection, from_version: int) -> None:
        """Bring an older database up to the current schema.

        Version 0 is either a brand-new file or a v0.1.x database whose table
        was named ``cache``. That old table stored responses keyed by a
        fingerprint computed with different rules, so its rows cannot be
        trusted; it is dropped rather than migrated, and the user gets a clean
        (empty) cache instead of silently wrong hits.
        """
        if from_version < 1:
            legacy = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='cache'"
            ).fetchone()
            if legacy is not None:
                conn.execute("DROP TABLE cache")

    # ------------------------------------------------------------------- rows

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> CacheEntry:
        return CacheEntry(
            key=row["key"],
            namespace=row["namespace"],
            provider=row["provider"],
            model=row["model"],
            payload=json.loads(row["payload"]),
            created_at=row["created_at"],
            accessed_at=row["accessed_at"],
            expires_at=row["expires_at"],
            hits=row["hits"],
            size_bytes=row["size_bytes"],
            cost_usd=row["cost_usd"],
            usage=Usage(
                prompt_tokens=row["prompt_tokens"],
                completion_tokens=row["completion_tokens"],
                total_tokens=row["total_tokens"],
            ),
            tags=json.loads(row["tags"] or "[]"),
            embedding=_unpack_embedding(row["embedding"]),
            prompt_digest=row["prompt_digest"],
        )

    # ------------------------------------------------------------------- core

    def get(self, key: str, namespace: str = "default") -> Optional[CacheEntry]:
        row = self._conn.execute(
            f"SELECT {_COLUMNS} FROM entries WHERE namespace = ? AND key = ?",
            (namespace, key),
        ).fetchone()
        return self._row_to_entry(row) if row is not None else None

    def set(self, entry: CacheEntry) -> None:
        payload = json.dumps(entry.payload, ensure_ascii=False, default=str)
        if not entry.size_bytes:
            entry.size_bytes = len(payload.encode("utf-8"))
        with self._write_lock:
            self._conn.execute(
                """
                INSERT INTO entries (
                    key, namespace, provider, model, payload, created_at, accessed_at,
                    expires_at, hits, size_bytes, cost_usd, prompt_tokens,
                    completion_tokens, total_tokens, tags, embedding, prompt_digest
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(namespace, key) DO UPDATE SET
                    payload=excluded.payload,
                    provider=excluded.provider,
                    model=excluded.model,
                    created_at=excluded.created_at,
                    accessed_at=excluded.accessed_at,
                    expires_at=excluded.expires_at,
                    size_bytes=excluded.size_bytes,
                    cost_usd=excluded.cost_usd,
                    prompt_tokens=excluded.prompt_tokens,
                    completion_tokens=excluded.completion_tokens,
                    total_tokens=excluded.total_tokens,
                    tags=excluded.tags,
                    embedding=excluded.embedding,
                    prompt_digest=excluded.prompt_digest
                """,
                (
                    entry.key,
                    entry.namespace,
                    entry.provider,
                    entry.model,
                    payload,
                    entry.created_at,
                    entry.accessed_at,
                    entry.expires_at,
                    entry.hits,
                    entry.size_bytes,
                    entry.cost_usd,
                    entry.usage.prompt_tokens,
                    entry.usage.completion_tokens,
                    entry.usage.total_tokens,
                    json.dumps(entry.tags),
                    _pack_embedding(entry.embedding),
                    entry.prompt_digest,
                ),
            )

    def delete(self, key: str, namespace: str = "default") -> bool:
        with self._write_lock:
            cursor = self._conn.execute(
                "DELETE FROM entries WHERE namespace = ? AND key = ?", (namespace, key)
            )
            return cursor.rowcount > 0

    def clear(self, namespace: Optional[str] = None) -> int:
        with self._write_lock:
            if namespace is None:
                cursor = self._conn.execute("DELETE FROM entries")
            else:
                cursor = self._conn.execute(
                    "DELETE FROM entries WHERE namespace = ?", (namespace,)
                )
            return cursor.rowcount

    def touch(self, key: str, namespace: str = "default") -> None:
        with self._write_lock:
            self._conn.execute(
                "UPDATE entries SET accessed_at = ?, hits = hits + 1 "
                "WHERE namespace = ? AND key = ?",
                (time.time(), namespace, key),
            )

    # ------------------------------------------------------------- inspection

    def count(self, namespace: Optional[str] = None) -> int:
        if namespace is None:
            return self._conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
        return self._conn.execute(
            "SELECT COUNT(*) FROM entries WHERE namespace = ?", (namespace,)
        ).fetchone()[0]

    def total_size(self, namespace: Optional[str] = None) -> int:
        if namespace is None:
            row = self._conn.execute("SELECT COALESCE(SUM(size_bytes),0) FROM entries")
        else:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(size_bytes),0) FROM entries WHERE namespace = ?",
                (namespace,),
            )
        return int(row.fetchone()[0])

    def iter_entries(
        self,
        namespace: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CacheEntry]:
        where, params = self._build_where(namespace, provider, model, None, None)
        sql = f"SELECT {_COLUMNS} FROM entries{where} ORDER BY created_at DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params = params + [limit]
        for row in self._conn.execute(sql, params):
            yield self._row_to_entry(row)

    @staticmethod
    def _build_where(
        namespace: Optional[str],
        provider: Optional[str],
        model: Optional[str],
        tag: Optional[str],
        older_than: Optional[float],
    ) -> Tuple[str, List[Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if namespace is not None:
            clauses.append("namespace = ?")
            params.append(namespace)
        if provider is not None:
            clauses.append("provider = ?")
            params.append(provider)
        if model is not None:
            clauses.append("model = ?")
            params.append(model)
        if tag is not None:
            # Tags are a JSON array; a LIKE on the quoted form is exact enough
            # because json.dumps always emits '"tag"' with no interior quotes.
            clauses.append("tags LIKE ?")
            params.append(f'%"{tag}"%')
        if older_than is not None:
            clauses.append("created_at < ?")
            params.append(older_than)
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", params

    # ------------------------------------------------------------ maintenance

    def invalidate(
        self,
        namespace: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        tag: Optional[str] = None,
        older_than: Optional[float] = None,
    ) -> int:
        where, params = self._build_where(namespace, provider, model, tag, older_than)
        with self._write_lock:
            cursor = self._conn.execute(f"DELETE FROM entries{where}", params)
            return cursor.rowcount

    def purge_expired(self, now: Optional[float] = None) -> int:
        moment = now if now is not None else time.time()
        with self._write_lock:
            cursor = self._conn.execute(
                "DELETE FROM entries WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (moment,),
            )
            return cursor.rowcount

    def enforce_limits(
        self, max_entries: Optional[int], max_size_bytes: Optional[int], policy: str
    ) -> int:
        if policy == "none" or (max_entries is None and max_size_bytes is None):
            return 0

        order_by = {
            "lru": "accessed_at ASC",
            "lfu": "hits ASC, accessed_at ASC",
            "fifo": "created_at ASC",
        }[policy]

        evicted = 0
        with self._write_lock:
            conn = self._conn
            if max_entries is not None:
                excess = self.count() - max_entries
                if excess > 0:
                    conn.execute(
                        "DELETE FROM entries WHERE rowid IN ("
                        f"SELECT rowid FROM entries ORDER BY {order_by} LIMIT ?)",
                        (excess,),
                    )
                    evicted += excess

            if max_size_bytes is not None:
                total = self.total_size()
                if total > max_size_bytes:
                    # Walk candidates worst-first, accumulating until the
                    # projected total fits. Doing this in one pass avoids the
                    # repeated full-table SUM a naive delete-and-recheck loop
                    # would perform.
                    doomed: List[int] = []
                    for row in conn.execute(
                        f"SELECT rowid, size_bytes FROM entries ORDER BY {order_by}"
                    ):
                        if total <= max_size_bytes:
                            break
                        doomed.append(row["rowid"])
                        total -= row["size_bytes"]
                    if doomed:
                        placeholders = ",".join("?" * len(doomed))
                        conn.execute(
                            f"DELETE FROM entries WHERE rowid IN ({placeholders})", doomed
                        )
                        evicted += len(doomed)
        return evicted

    def iter_embeddings(
        self, namespace: str, provider: str, model: str, limit: int
    ) -> Iterator[CacheEntry]:
        """Candidate entries for semantic search, most recent first.

        Restricted to the same provider and model because a stored answer from
        one model is not a valid substitute for another, however similar the
        prompts are.
        """
        sql = (
            f"SELECT {_COLUMNS} FROM entries "
            "WHERE namespace = ? AND provider = ? AND model = ? AND embedding IS NOT NULL "
            "ORDER BY accessed_at DESC LIMIT ?"
        )
        for row in self._conn.execute(sql, (namespace, provider, model, limit)):
            yield self._row_to_entry(row)

    def aggregate(self, namespace: Optional[str] = None) -> Dict[str, Any]:
        """Per-provider/model rollup used by ``ai-cache stats``."""
        where, params = self._build_where(namespace, None, None, None, None)
        rows = self._conn.execute(
            "SELECT provider, model, COUNT(*) AS n, SUM(hits) AS hits, "
            "SUM(size_bytes) AS bytes, SUM(cost_usd * hits) AS saved "
            f"FROM entries{where} GROUP BY provider, model ORDER BY saved DESC",
            params,
        ).fetchall()
        return {
            "by_model": [
                {
                    "provider": r["provider"],
                    "model": r["model"],
                    "entries": r["n"],
                    "hits": r["hits"] or 0,
                    "size_bytes": r["bytes"] or 0,
                    "saved_usd": round(r["saved"] or 0.0, 6),
                }
                for r in rows
            ]
        }

    def vacuum(self) -> None:
        """Reclaim file space after large deletions."""
        with self._write_lock:
            self._conn.execute("VACUUM")

    def file_size(self) -> int:
        """On-disk size, which exceeds ``total_size()`` due to indexes and WAL."""
        try:
            return self.path.stat().st_size
        except OSError:
            return 0

    def stats(self) -> Dict[str, Any]:
        base = super().stats()
        base["file_size_bytes"] = self.file_size()
        base["path"] = str(self.path)
        return base

    def close(self) -> None:
        self._closed = True
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            finally:
                self._local.conn = None
