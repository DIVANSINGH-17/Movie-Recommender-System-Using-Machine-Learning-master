"""Feedback on shown recommendations.

Offline evaluation can only judge films a user happened to rate. Recording what was shown and
what was opened measures the recommendations themselves, split by model build.
"""

from __future__ import annotations

import enum
from collections.abc import Sequence
from dataclasses import dataclass

from movie_recommender.storage.database import Database, now_text


class EventKind(enum.StrEnum):
    SHOWN = "shown"
    OPENED = "opened"
    SAVED = "saved"
    DISMISSED = "dismissed"


@dataclass(frozen=True, slots=True)
class BuildPerformance:
    """How recommendations from one model build were received."""

    build_id: str
    shown: int
    opened: int
    saved: int
    dismissed: int

    @property
    def open_rate(self) -> float:
        return self.opened / self.shown if self.shown else 0.0

    @property
    def save_rate(self) -> float:
        return self.saved / self.shown if self.shown else 0.0


class EventRepository:
    def __init__(self, database: Database) -> None:
        self._db = database

    def record_shown(self, user_id: int | None, movie_ids: Sequence[int], build_id: str) -> None:
        """Log one displayed list; ranks follow the order of ``movie_ids``."""
        moment = now_text()
        rows = [
            (user_id, EventKind.SHOWN.value, movie_id, rank, build_id, moment)
            for rank, movie_id in enumerate(movie_ids, start=1)
        ]
        with self._db.transaction() as connection:
            connection.executemany(_INSERT, rows)

    def record(
        self,
        kind: EventKind,
        movie_id: int,
        build_id: str,
        user_id: int | None = None,
        rank: int | None = None,
    ) -> None:
        with self._db.transaction() as connection:
            connection.execute(_INSERT, (user_id, kind.value, movie_id, rank, build_id, now_text()))

    def performance(self) -> list[BuildPerformance]:
        """Totals per build, most recent build first."""
        rows = self._db.query(
            """
            SELECT build_id,
                   count(*) FILTER (WHERE kind = 'shown')     AS shown,
                   count(*) FILTER (WHERE kind = 'opened')    AS opened,
                   count(*) FILTER (WHERE kind = 'saved')     AS saved,
                   count(*) FILTER (WHERE kind = 'dismissed') AS dismissed
              FROM events GROUP BY build_id ORDER BY build_id DESC
            """
        )
        return [BuildPerformance(**dict(row)) for row in rows]

    def open_rate_by_rank(self, build_id: str) -> dict[int, float]:
        """Share of shown movies opened at each position, which exposes position bias."""
        rows = self._db.query(
            """
            SELECT rank,
                   count(*) FILTER (WHERE kind = 'shown')  AS shown,
                   count(*) FILTER (WHERE kind = 'opened') AS opened
              FROM events WHERE build_id = ? AND rank IS NOT NULL
             GROUP BY rank ORDER BY rank
            """,
            (build_id,),
        )
        return {row["rank"]: row["opened"] / row["shown"] for row in rows if row["shown"]}


_INSERT = (
    "INSERT INTO events (user_id, kind, movie_id, rank, build_id, occurred_at) "
    "VALUES (?, ?, ?, ?, ?, ?)"
)
