"""User-curated, ordered lists of movies."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence

from movie_recommender.exceptions import DuplicateError, StorageError, UserNotFoundError
from movie_recommender.models import Collection
from movie_recommender.storage.database import Database


class CollectionRepository:
    """Every method takes the owner's id, so one user cannot reach another's collections."""

    def __init__(self, database: Database) -> None:
        self._db = database

    def create(self, user_id: int, name: str, description: str = "") -> Collection:
        cleaned = _clean_name(name)
        try:
            with self._db.transaction() as connection:
                cursor = connection.execute(
                    "INSERT INTO collections (user_id, name, description) VALUES (?, ?, ?)",
                    (user_id, cleaned, description.strip()),
                )
        except sqlite3.IntegrityError as error:
            if "FOREIGN KEY" in str(error):
                raise UserNotFoundError(user_id) from None
            raise DuplicateError(f"you already have a collection named {cleaned!r}") from None
        return Collection(int(cursor.lastrowid or 0), user_id, cleaned, description.strip())

    def get(self, user_id: int, collection_id: int) -> Collection:
        row = self._db.query_one(
            "SELECT * FROM collections WHERE collection_id = ? AND user_id = ?",
            (collection_id, user_id),
        )
        if row is None:
            raise StorageError(f"no such collection: {collection_id}")
        return _collection(row, self._movie_ids(collection_id))

    def of_user(self, user_id: int) -> list[Collection]:
        rows = self._db.query(
            "SELECT * FROM collections WHERE user_id = ? ORDER BY name", (user_id,)
        )
        return [_collection(row, self._movie_ids(row["collection_id"])) for row in rows]

    def rename(
        self, user_id: int, collection_id: int, name: str, description: str | None = None
    ) -> Collection:
        cleaned = _clean_name(name)
        try:
            with self._db.transaction() as connection:
                current = self.get(user_id, collection_id)
                text = current.description if description is None else description.strip()
                connection.execute(
                    "UPDATE collections SET name = ?, description = ? WHERE collection_id = ?",
                    (cleaned, text, collection_id),
                )
        except sqlite3.IntegrityError:
            raise DuplicateError(f"you already have a collection named {cleaned!r}") from None
        return self.get(user_id, collection_id)

    def delete(self, user_id: int, collection_id: int) -> None:
        with self._db.transaction() as connection:
            self.get(user_id, collection_id)
            connection.execute(
                "DELETE FROM collections WHERE collection_id = ?", (collection_id,)
            )

    def add_movie(self, user_id: int, collection_id: int, movie_id: int) -> Collection:
        """Append a movie; adding one that is already listed changes nothing."""
        with self._db.transaction() as connection:
            self.get(user_id, collection_id)
            connection.execute(
                "INSERT INTO collection_movies "
                "SELECT ?, ?, coalesce(max(position), -1) + 1 FROM collection_movies "
                "WHERE collection_id = ? "
                "ON CONFLICT (collection_id, movie_id) DO NOTHING",
                (collection_id, movie_id, collection_id),
            )
            return self.get(user_id, collection_id)

    def remove_movie(self, user_id: int, collection_id: int, movie_id: int) -> Collection:
        with self._db.transaction() as connection:
            self.get(user_id, collection_id)
            connection.execute(
                "DELETE FROM collection_movies WHERE collection_id = ? AND movie_id = ?",
                (collection_id, movie_id),
            )
            return self.get(user_id, collection_id)

    def reorder(self, user_id: int, collection_id: int, movie_ids: Sequence[int]) -> Collection:
        """Set a new order, which must contain exactly the current movies.

        Demanding the full list means a stale page cannot drop movies added since it was loaded.
        """
        with self._db.transaction() as connection:
            current = self.get(user_id, collection_id)
            if sorted(movie_ids) != sorted(current.movie_ids):
                raise StorageError("the new order must list every movie in the collection once")
            connection.executemany(
                "UPDATE collection_movies SET position = ? "
                "WHERE collection_id = ? AND movie_id = ?",
                [(index, collection_id, movie_id) for index, movie_id in enumerate(movie_ids)],
            )
            return self.get(user_id, collection_id)

    def _movie_ids(self, collection_id: int) -> tuple[int, ...]:
        rows = self._db.query(
            "SELECT movie_id FROM collection_movies WHERE collection_id = ? ORDER BY position",
            (collection_id,),
        )
        return tuple(row["movie_id"] for row in rows)


def _clean_name(name: str) -> str:
    cleaned = " ".join(name.split())
    if not cleaned or len(cleaned) > 100:
        raise StorageError("a collection name must have 1 to 100 characters")
    return cleaned


def _collection(row: sqlite3.Row, movie_ids: tuple[int, ...]) -> Collection:
    return Collection(
        row["collection_id"], row["user_id"], row["name"], row["description"], movie_ids
    )
