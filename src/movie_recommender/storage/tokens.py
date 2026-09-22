"""Bearer tokens for the HTTP API."""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from movie_recommender.exceptions import UserNotFoundError
from movie_recommender.storage.database import Database, now_text, to_text

TOKEN_PREFIX = "mrt_"
SECRET_BYTES = 32


@dataclass(frozen=True, slots=True)
class IssuedToken:
    """A new token. ``secret`` exists only here; the database keeps a digest of it."""

    secret: str = field(repr=False)
    expires_at: datetime


class TokenRepository:
    """Stores digests, so a copy of the database cannot be used to sign in.

    A plain SHA-256 is enough because the secret is 256 random bits. Slow password hashes exist
    to protect guessable inputs, and would add their cost to every request here.
    """

    def __init__(self, database: Database) -> None:
        self._db = database

    def issue(self, user_id: int, label: str = "", days: int = 90) -> IssuedToken:
        secret = TOKEN_PREFIX + secrets.token_urlsafe(SECRET_BYTES)
        expires_at = datetime.now(UTC) + timedelta(days=days)
        try:
            with self._db.transaction() as connection:
                connection.execute(
                    "INSERT INTO tokens (user_id, digest, label, created_at, expires_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (user_id, _digest(secret), label.strip(), now_text(), to_text(expires_at)),
                )
        except sqlite3.IntegrityError:
            raise UserNotFoundError(user_id) from None
        return IssuedToken(secret, expires_at)

    def authenticate(self, secret: str) -> int | None:
        """The user a token belongs to, or None if it is unknown or expired."""
        if not secret.startswith(TOKEN_PREFIX):
            return None
        row = self._db.query_one(
            "SELECT user_id FROM tokens WHERE digest = ? AND expires_at > ?",
            (_digest(secret), now_text()),
        )
        return None if row is None else int(row["user_id"])

    def revoke(self, secret: str) -> bool:
        with self._db.transaction() as connection:
            cursor = connection.execute("DELETE FROM tokens WHERE digest = ?", (_digest(secret),))
        return cursor.rowcount > 0

    def revoke_all(self, user_id: int) -> int:
        with self._db.transaction() as connection:
            cursor = connection.execute("DELETE FROM tokens WHERE user_id = ?", (user_id,))
        return cursor.rowcount

    def purge_expired(self) -> int:
        with self._db.transaction() as connection:
            cursor = connection.execute("DELETE FROM tokens WHERE expires_at <= ?", (now_text(),))
        return cursor.rowcount


def _digest(secret: str) -> bytes:
    return hashlib.sha256(secret.encode("utf-8")).digest()
