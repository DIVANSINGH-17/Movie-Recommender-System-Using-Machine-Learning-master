"""Turning the raw TMDB tables into ``Movie`` records."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

from movie_recommender.data import parsing
from movie_recommender.data.loader import RawTMDB
from movie_recommender.exceptions import DataError
from movie_recommender.models import Movie

logger = logging.getLogger(__name__)

# Longer than any theatrical release; TMDB uses 0 for "unknown" and has a few data-entry slips.
MAX_RUNTIME_MINUTES = 900


@dataclass(slots=True)
class CleaningReport:
    """What cleaning kept, and why it dropped the rest."""

    rows_in: int = 0
    movies_out: int = 0
    dropped: Counter[str] = field(default_factory=Counter)

    @property
    def rows_dropped(self) -> int:
        return self.dropped.total()


def clean_tmdb(raw: RawTMDB) -> tuple[list[Movie], CleaningReport]:
    """Join movies with their credits and convert each row.

    The join is on TMDB id. Joining on title, as the original notebook did, multiplies rows for
    films that share a name ("The Host", "Batman", "Out of the Blue") and mixes up their casts.
    """
    report = CleaningReport(rows_in=len(raw.movies))
    credits = raw.credits.drop_duplicates("movie_id", keep="first")
    merged = raw.movies.merge(
        credits[["movie_id", "cast", "crew"]],
        how="left",
        left_on="id",
        right_on="movie_id",
        validate="many_to_one",
    )

    movies: dict[int, Movie] = {}
    for row in merged.to_dict("records"):
        movie = _to_movie(row)
        reason = _rejection_reason(movie)
        if reason is None and movie.movie_id in movies:
            reason = "duplicate id"
        if reason is not None:
            report.dropped[reason] += 1
            continue
        movies[movie.movie_id] = movie

    report.movies_out = len(movies)
    if not movies:
        raise DataError("no usable movies were left after cleaning")
    logger.info(
        "cleaned catalogue",
        extra={"rows": report.rows_in, "kept": report.movies_out, "dropped": dict(report.dropped)},
    )
    return list(movies.values()), report


def _to_movie(row: dict) -> Movie:
    runtime = parsing.parse_int(row.get("runtime"))
    if runtime is not None and not 0 < runtime <= MAX_RUNTIME_MINUTES:
        runtime = None
    return Movie(
        movie_id=int(row["id"]),
        title=parsing.parse_text(row.get("title")),
        overview=parsing.parse_text(row.get("overview")),
        genres=parsing.parse_names(row.get("genres")),
        keywords=parsing.parse_names(row.get("keywords")),
        cast=parsing.parse_cast(row.get("cast")),
        directors=parsing.parse_directors(row.get("crew")),
        year=parsing.parse_year(row.get("release_date")),
        runtime=runtime,
        vote_average=parsing.parse_float(row.get("vote_average")) or 0.0,
        vote_count=parsing.parse_int(row.get("vote_count"), 0) or 0,
        popularity=parsing.parse_float(row.get("popularity")) or 0.0,
        language=parsing.parse_text(row.get("original_language")),
    )


def _rejection_reason(movie: Movie) -> str | None:
    """Only drop rows that could never be recommended sensibly.

    A missing overview or year alone is tolerated because genres, cast and keywords usually
    still describe the film well enough.
    """
    if not movie.title:
        return "no title"
    if not (movie.overview or movie.genres or movie.keywords or movie.cast):
        return "no descriptive data"
    return None


def movies_to_frame(movies: list[Movie]) -> pd.DataFrame:
    """Tabular view used by analytics and exports, with one positional row per movie."""
    frame = pd.DataFrame([movie.to_dict() for movie in movies])
    for column in ("year", "runtime"):
        frame[column] = frame[column].astype("Int64")
    return frame
