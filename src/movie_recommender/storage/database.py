"""SQLite connection handling and schema migrations."""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from movie_recommender.exceptions import StorageError

logger = logging.getLogger(__name__)

# Applied in order; ``PRAGMA user_version`` records how many have run. Never edit an entry that
# has been released, only append.
MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE users (
        user_id    INTEGER PRIMARY KEY,
        name       TEXT NOT NULL COLLATE NOCASE UNIQUE CHECK (length(trim(name)) > 0),
        created_at TEXT NOT NULL
    ) STRICT;

    CREATE TABLE ratings (
        user_id  INTEGER NOT NULL REFERENCES users ON DELETE CASCADE,
        movie_id INTEGER NOT NULL,
        stars    REAL NOT NULL CHECK (stars BETWEEN 0.5 AND 5 AND stars * 2 = round(stars * 2)),
        rated_at TEXT NOT NULL,
        PRIMARY KEY (user_id, movie_id)
    ) STRICT, WITHOUT ROWID;

    CREATE INDEX ratings_by_time ON ratings (user_id, rated_at);
    """,
    """
    CREATE TABLE watchlist (
        user_id  INTEGER NOT NULL REFERENCES users ON DELETE CASCADE,
        movie_id INTEGER NOT NULL,
        added_at TEXT NOT NULL,
        note     TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (user_id, movie_id)
    ) STRICT, WITHOUT ROWID;

    CREATE TABLE dismissals (
        user_id      INTEGER NOT NULL REFERENCES users ON DELETE CASCADE,
        movie_id     INTEGER NOT NULL,
        dismissed_at TEXT NOT NULL,
        PRIMARY KEY (user_id, movie_id)
    ) STRICT, WITHOUT ROWID;
    """,
    """
    CREATE TABLE collections (
        collection_id INTEGER PRIMARY KEY,
        user_id       INTEGER NOT NULL REFERENCES users ON DELETE CASCADE,
        name          TEXT NOT NULL COLLATE NOCASE CHECK (length(trim(name)) > 0),
        description   TEXT NOT NULL DEFAULT '',
        UNIQUE (user_id, name)
    ) STRICT;

    CREATE TABLE collection_movies (
        collection_id INTEGER NOT NULL REFERENCES collections ON DELETE CASCADE,
        movie_id      INTEGER NOT NULL,
        position      INTEGER NOT NULL,
        PRIMARY KEY (collection_id, movie_id)
    ) STRICT, WITHOUT ROWID;
    """,
    """
    CREATE TABLE events (
        event_id    INTEGER PRIMARY KEY,
        user_id     INTEGER REFERENCES users ON DELETE CASCADE,
        kind        TEXT NOT NULL,
        movie_id    INTEGER NOT NULL,
        rank        INTEGER,
        build_id    TEXT NOT NULL DEFAULT '',
        occurred_at TEXT NOT NULL
    ) STRICT;

    CREATE INDEX events_by_build ON events (build_id, kind);
    """,
    """
    CREATE TABLE tokens (
        token_id   INTEGER PRIMARY KEY,
        user_id    INTEGER NOT NULL REFERENCES users ON DELETE CASCADE,
        digest     BLOB NOT NULL UNIQUE,
        label      TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        expires_at TEXT NOT NULL
    ) STRICT;
    """,
)


class Database:
    """One SQLite file shared by all threads of a process.

    Each thread gets its own connection, because a transaction belongs to a connection and web
    requests must not end up inside each other's. Write-ahead logging lets readers continue
    while a write is in progress.
    """

    def __init__(self, path: Path | str) -> None:
        self._path = str(path)
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._lock = threading.Lock()
        if self._path == ":memory:":
            raise StorageError("in-memory databases are not shared between threads; use a file")
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._migrate()

    def _connection(self) -> sqlite3.Connection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            # Autocommit mode: transactions are opened explicitly in ``transaction``.
            connection = sqlite3.connect(
                self._path, timeout=10, isolation_level=None, check_same_thread=False
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = NORMAL")
            self._local.connection = connection
            with self._lock:
                self._connections.append(connection)
        return connection

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Run a block atomically. Nested use joins the transaction already in progress."""
        connection = self._connection()
        if connection.in_transaction:
            yield connection
            return
        # IMMEDIATE takes the write lock now, so a read-then-write block cannot fail half way
        # because another writer got in between.
        connection.execute("BEGIN IMMEDIATE")
        try:
            yield connection
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        connection.execute("COMMIT")

    def query(self, sql: str, parameters: tuple = ()) -> list[sqlite3.Row]:
        return self._connection().execute(sql, parameters).fetchall()

    def query_one(self, sql: str, parameters: tuple = ()) -> sqlite3.Row | None:
        return self._connection().execute(sql, parameters).fetchone()

    @property
    def version(self) -> int:
        return int(self._connection().execute("PRAGMA user_version").fetchone()[0])

    def _migrate(self) -> None:
        connection = self._connection()
        if self.version > len(MIGRATIONS):
            raise StorageError(f"{self._path} was created by a newer version of this application")
        while (version := self.version) < len(MIGRATIONS):
            # executescript commits any open transaction, so the script brings its own.
            script = (
                f"BEGIN IMMEDIATE;\n{MIGRATIONS[version]}\n"
                f"PRAGMA user_version = {version + 1};\nCOMMIT;"
            )
            try:
                connection.executescript(script)
            except sqlite3.Error as error:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                if self.version > version:
                    continue  # another process applied it while this one waited for the lock
                raise StorageError(f"migration {version + 1} failed: {error}") from error
            logger.info("migrated database", extra={"version": version + 1})

    def close(self) -> None:
        """Close every thread's connection. Call only once other threads have stopped."""
        with self._lock:
            for connection in self._connections:
                connection.close()
            self._connections.clear()
        self._local = threading.local()


def now_text() -> str:
    """Current UTC time in the sortable form used by every timestamp column."""
    return to_text(datetime.now(UTC))


def to_text(moment: datetime) -> str:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).isoformat(timespec="microseconds")


def from_text(text: str) -> datetime:
    return datetime.fromisoformat(text)
