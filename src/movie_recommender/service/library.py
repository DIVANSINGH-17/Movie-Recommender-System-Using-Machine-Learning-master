"""A user's own data: ratings, watchlist, collections and exports."""

from __future__ import annotations

import csv
import io
from collections.abc import Callable
from dataclasses import dataclass

from movie_recommender.catalog import MovieCatalog
from movie_recommender.importers.base import ImportResult, match_ratings
from movie_recommender.importers.formats import read_export
from movie_recommender.models import Movie
from movie_recommender.search.titles import TitleIndex
from movie_recommender.storage.collections import CollectionRepository
from movie_recommender.storage.database import Database
from movie_recommender.storage.events import EventRepository
from movie_recommender.storage.tokens import TokenRepository
from movie_recommender.storage.users import (
    DismissalRepository,
    RatingRepository,
    UserRepository,
    WatchlistRepository,
)

# A cell starting with one of these is run as a formula by spreadsheet programs.
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


@dataclass(frozen=True, slots=True)
class ImportSummary:
    result: ImportResult
    stored: int

    @property
    def already_rated(self) -> int:
        return len(self.result.matched) - self.stored


class Library:
    """Groups the repositories that share one database."""

    def __init__(self, database: Database) -> None:
        self._database = database
        self.users = UserRepository(database)
        self.ratings = RatingRepository(database)
        self.watchlist = WatchlistRepository(database)
        self.dismissals = DismissalRepository(database)
        self.collections = CollectionRepository(database)
        self.events = EventRepository(database)
        self.tokens = TokenRepository(database)

    def import_ratings(
        self,
        user_id: int,
        content: bytes,
        titles: TitleIndex,
        service: str | None = None,
        overwrite: bool = False,
    ) -> ImportSummary:
        """Add the ratings in an exported file to a user's history."""
        self.users.get(user_id)
        result = match_ratings(read_export(content, service), titles)
        stored = self.ratings.import_many(
            user_id,
            ((match.movie.movie_id, match.stars, match.rated_at) for match in result.matched),
            overwrite=overwrite,
        )
        return ImportSummary(result, stored)

    def export_ratings(self, user_id: int, catalog: MovieCatalog) -> str:
        """Ratings as CSV, in the format the generic importer reads back."""
        self.users.get(user_id)
        return _to_csv(
            ("title", "year", "stars", "rated_at", "tmdb_id"),
            (
                (
                    _title(catalog, rating.movie_id, lambda movie: movie.title),
                    _title(catalog, rating.movie_id, lambda movie: str(movie.year or "")),
                    rating.stars,
                    rating.rated_at.date().isoformat(),
                    rating.movie_id,
                )
                for rating in self.ratings.of_user(user_id)
            ),
        )

    def export_watchlist(self, user_id: int, catalog: MovieCatalog) -> str:
        self.users.get(user_id)
        return _to_csv(
            ("title", "year", "added_at", "note", "tmdb_id"),
            (
                (
                    _title(catalog, entry.movie_id, lambda movie: movie.title),
                    _title(catalog, entry.movie_id, lambda movie: str(movie.year or "")),
                    entry.added_at.date().isoformat(),
                    _neutralise(entry.note),
                    entry.movie_id,
                )
                for entry in self.watchlist.of_user(user_id)
            ),
        )

    def close(self) -> None:
        self._database.close()


def _title(catalog: MovieCatalog, movie_id: int, value: Callable[[Movie], str]) -> str:
    return value(catalog.get(movie_id)) if movie_id in catalog else ""


def _neutralise(text: str) -> str:
    """Stop user-written text from being evaluated when the export is opened as a sheet."""
    return f"'{text}" if text.startswith(_FORMULA_PREFIXES) else text


def _to_csv(header, rows) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()
