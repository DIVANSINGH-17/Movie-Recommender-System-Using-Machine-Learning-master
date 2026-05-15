"""Users, their ratings, and what they want to see or never see again."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from datetime import datetime

from movie_recommender.exceptions import DuplicateError, StorageError, UserNotFoundError
from movie_recommender.models import Rating, User, WatchlistEntry, validate_stars
from movie_recommender.storage.database import Database, from_text, now_text, to_text

MAX_NAME_LENGTH = 60


class UserRepository:
    def __init__(self, database: Database) -> None:
        self._db = database

    def create(self, name: str) -> User:
        cleaned = " ".join(name.split())
        if not cleaned or len(cleaned) > MAX_NAME_LENGTH:
            raise StorageError(f"a user name must have 1 to {MAX_NAME_LENGTH} characters")
        created = now_text()
        try:
            with self._db.transaction() as connection:
                cursor = connection.execute(
                    "INSERT INTO users (name, created_at) VALUES (?, ?)", (cleaned, created)
                )
        except sqlite3.IntegrityError:
            raise DuplicateError(f"the user name {cleaned!r} is taken") from None
        return User(int(cursor.lastrowid or 0), cleaned, from_text(created))

    def get(self, user_id: int) -> User:
        row = self._db.query_one("SELECT * FROM users WHERE user_id = ?", (user_id,))
        if row is None:
            raise UserNotFoundError(user_id)
        return _user(row)

    def find(self, name: str) -> User | None:
        """Look up by name, ignoring case."""
        row = self._db.query_one("SELECT * FROM users WHERE name = ?", (" ".join(name.split()),))
        return _user(row) if row else None

    def get_or_create(self, name: str) -> User:
        with self._db.transaction():
            return self.find(name) or self.create(name)

    def all(self) -> list[User]:
        return [_user(row) for row in self._db.query("SELECT * FROM users ORDER BY name")]

    def delete(self, user_id: int) -> None:
        """Remove a user and, through cascading keys, everything they own."""
        with self._db.transaction() as connection:
            cursor = connection.execute("DELETE FROM users WHERE user_id = ?", (user_id,))
            if cursor.rowcount == 0:
                raise UserNotFoundError(user_id)


class RatingRepository:
    def __init__(self, database: Database) -> None:
        self._db = database

    def rate(self, user_id: int, movie_id: int, stars: float) -> Rating:
        """Record a rating, replacing any earlier one for the same movie.

        Rating a film means it has been seen, so it also leaves the watchlist.
        """
        validate_stars(stars)
        rated_at = now_text()
        try:
            with self._db.transaction() as connection:
                _upsert_rating(connection, user_id, movie_id, stars, rated_at)
                connection.execute(
                    "DELETE FROM watchlist WHERE user_id = ? AND movie_id = ?",
                    (user_id, movie_id),
                )
        except sqlite3.IntegrityError:
            raise UserNotFoundError(user_id) from None
        return Rating(user_id, movie_id, float(stars), from_text(rated_at))

    def import_many(
        self,
        user_id: int,
        ratings: Iterable[tuple[int, float, datetime | None]],
        overwrite: bool = False,
    ) -> int:
        """Store ratings from another service in one transaction and return how many changed.

        By default a rating already made here wins over the imported one.
        """
        changed = 0
        try:
            with self._db.transaction() as connection:
                for movie_id, stars, rated_at in ratings:
                    validate_stars(stars)
                    when = to_text(rated_at) if rated_at else now_text()
                    if overwrite:
                        cursor = _upsert_rating(connection, user_id, movie_id, stars, when)
                    else:
                        cursor = connection.execute(
                            "INSERT INTO ratings VALUES (?, ?, ?, ?) "
                            "ON CONFLICT (user_id, movie_id) DO NOTHING",
                            (user_id, movie_id, float(stars), when),
                        )
                    changed += cursor.rowcount
        except sqlite3.IntegrityError:
            raise UserNotFoundError(user_id) from None
        return changed

    def remove(self, user_id: int, movie_id: int) -> bool:
        with self._db.transaction() as connection:
            cursor = connection.execute(
                "DELETE FROM ratings WHERE user_id = ? AND movie_id = ?", (user_id, movie_id)
            )
        return cursor.rowcount > 0

    def of_user(self, user_id: int) -> list[Rating]:
        """A user's ratings, most recent first."""
        rows = self._db.query(
            "SELECT * FROM ratings WHERE user_id = ? ORDER BY rated_at DESC, movie_id", (user_id,)
        )
        return [
            Rating(row["user_id"], row["movie_id"], row["stars"], from_text(row["rated_at"]))
            for row in rows
        ]

    def stars(self, user_id: int, movie_id: int) -> float | None:
        row = self._db.query_one(
            "SELECT stars FROM ratings WHERE user_id = ? AND movie_id = ?", (user_id, movie_id)
        )
        return None if row is None else float(row["stars"])

    def count(self) -> int:
        row = self._db.query_one("SELECT count(*) AS total FROM ratings")
        return int(row["total"]) if row else 0


class WatchlistRepository:
    def __init__(self, database: Database) -> None:
        self._db = database

    def add(self, user_id: int, movie_id: int, note: str = "") -> WatchlistEntry:
        """Add a movie, or update the note if it is already listed."""
        added_at = now_text()
        try:
            with self._db.transaction() as connection:
                row = connection.execute(
                    "INSERT INTO watchlist VALUES (?, ?, ?, ?) "
                    "ON CONFLICT (user_id, movie_id) DO UPDATE SET note = excluded.note "
                    "RETURNING *",
                    (user_id, movie_id, added_at, note.strip()),
                ).fetchone()
        except sqlite3.IntegrityError:
            raise UserNotFoundError(user_id) from None
        return _entry(row)

    def remove(self, user_id: int, movie_id: int) -> bool:
        with self._db.transaction() as connection:
            cursor = connection.execute(
                "DELETE FROM watchlist WHERE user_id = ? AND movie_id = ?", (user_id, movie_id)
            )
        return cursor.rowcount > 0

    def of_user(self, user_id: int) -> list[WatchlistEntry]:
        rows = self._db.query(
            "SELECT * FROM watchlist WHERE user_id = ? ORDER BY added_at DESC, movie_id",
            (user_id,),
        )
        return [_entry(row) for row in rows]


class DismissalRepository:
    """Movies a user asked not to be shown again, which is not the same as disliking them."""

    def __init__(self, database: Database) -> None:
        self._db = database

    def dismiss(self, user_id: int, movie_id: int) -> None:
        try:
            with self._db.transaction() as connection:
                connection.execute(
                    "INSERT INTO dismissals VALUES (?, ?, ?) "
                    "ON CONFLICT (user_id, movie_id) DO NOTHING",
                    (user_id, movie_id, now_text()),
                )
        except sqlite3.IntegrityError:
            raise UserNotFoundError(user_id) from None

    def restore(self, user_id: int, movie_id: int) -> bool:
        with self._db.transaction() as connection:
            cursor = connection.execute(
                "DELETE FROM dismissals WHERE user_id = ? AND movie_id = ?", (user_id, movie_id)
            )
        return cursor.rowcount > 0

    def of_user(self, user_id: int) -> frozenset[int]:
        rows = self._db.query("SELECT movie_id FROM dismissals WHERE user_id = ?", (user_id,))
        return frozenset(row["movie_id"] for row in rows)


def _upsert_rating(
    connection: sqlite3.Connection, user_id: int, movie_id: int, stars: float, rated_at: str
) -> sqlite3.Cursor:
    return connection.execute(
        "INSERT INTO ratings VALUES (?, ?, ?, ?) ON CONFLICT (user_id, movie_id) "
        "DO UPDATE SET stars = excluded.stars, rated_at = excluded.rated_at",
        (user_id, movie_id, float(stars), rated_at),
    )


def _user(row: sqlite3.Row) -> User:
    return User(row["user_id"], row["name"], from_text(row["created_at"]))


def _entry(row: sqlite3.Row) -> WatchlistEntry:
    return WatchlistEntry(row["movie_id"], from_text(row["added_at"]), row["note"])
