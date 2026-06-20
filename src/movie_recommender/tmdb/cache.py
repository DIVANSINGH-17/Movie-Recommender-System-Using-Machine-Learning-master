"""A persistent key-value cache with expiry."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Cached:
    value: Any
    fresh: bool


class ResponseCache:
    """JSON values in a small SQLite file.

    Expired entries are still returned, marked as stale, because an old poster path is more
    useful than none when TMDB is unreachable. The cache is an optimisation: if its file cannot
    be used, lookups miss and the application carries on.
    """

    def __init__(
        self,
        path: Path,
        ttl_seconds: float,
        max_entries: int = 50_000,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._clock = clock
        self._lock = threading.Lock()
        self._writes = 0
        self._connection = self._open(path)

    @staticmethod
    def _open(path: Path) -> sqlite3.Connection | None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(
                path, check_same_thread=False, isolation_level=None, timeout=5
            )
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS responses ("
                "key TEXT PRIMARY KEY, value TEXT NOT NULL, stored_at REAL NOT NULL"
                ") STRICT, WITHOUT ROWID"
            )
            return connection
        except (OSError, sqlite3.Error) as error:
            logger.warning("response cache disabled", extra={"path": str(path), "error": error})
            return None

    def get(self, key: str) -> Cached | None:
        if self._connection is None:
            return None
        try:
            with self._lock:
                row = self._connection.execute(
                    "SELECT value, stored_at FROM responses WHERE key = ?", (key,)
                ).fetchone()
        except sqlite3.Error as error:
            logger.warning("cache read failed", extra={"error": error})
            return None
        if row is None:
            return None
        return Cached(json.loads(row[0]), self._clock() - row[1] < self._ttl)

    def put(self, key: str, value: Any) -> None:
        if self._connection is None:
            return
        try:
            with self._lock:
                self._connection.execute(
                    "INSERT OR REPLACE INTO responses VALUES (?, ?, ?)",
                    (key, json.dumps(value), self._clock()),
                )
                self._writes += 1
                if self._writes % 500 == 0:
                    self._evict()
        except sqlite3.Error as error:
            logger.warning("cache write failed", extra={"error": error})

    def _evict(self) -> None:
        """Drop the oldest entries beyond the size limit. The caller holds the lock."""
        assert self._connection is not None
        self._connection.execute(
            "DELETE FROM responses WHERE key IN ("
            "SELECT key FROM responses ORDER BY stored_at DESC LIMIT -1 OFFSET ?)",
            (self._max_entries,),
        )

    def clear(self) -> None:
        if self._connection is not None:
            with self._lock:
                self._connection.execute("DELETE FROM responses")

    def close(self) -> None:
        if self._connection is not None:
            with self._lock:
                self._connection.close()
            self._connection = None
