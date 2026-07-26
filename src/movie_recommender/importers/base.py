"""Shared machinery for matching exported ratings to the catalogue."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime

from movie_recommender.exceptions import ImportFormatError
from movie_recommender.features.text import title_key
from movie_recommender.models import Movie
from movie_recommender.search.titles import TitleIndex

MAX_EXPORT_BYTES = 20 * 1024 * 1024
# Release years often differ by one between services because of festival premieres.
YEAR_TOLERANCE = 1


@dataclass(frozen=True, slots=True)
class ExternalRating:
    """A rating as another service describes it, already converted to our star scale."""

    title: str
    year: int | None
    stars: float
    rated_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class MatchedRating:
    movie: Movie
    stars: float
    rated_at: datetime | None


@dataclass(frozen=True, slots=True)
class ImportResult:
    matched: tuple[MatchedRating, ...]
    unmatched: tuple[ExternalRating, ...]

    @property
    def match_rate(self) -> float:
        total = len(self.matched) + len(self.unmatched)
        return len(self.matched) / total if total else 0.0


def match_ratings(ratings: Iterable[ExternalRating], titles: TitleIndex) -> ImportResult:
    """Pair exported ratings with catalogue movies.

    Matching needs the same normalised title and a compatible year. Fuzzy matches are not used:
    silently rating the wrong film would distort someone's profile in a way they could not see.
    When a film was logged more than once, the latest entry counts.
    """
    matched: dict[int, MatchedRating] = {}
    unmatched: list[ExternalRating] = []
    for rating in ratings:
        movie = _find(rating, titles)
        if movie is None:
            unmatched.append(rating)
            continue
        earlier = matched.get(movie.movie_id)
        if earlier is None or _is_later(rating.rated_at, earlier.rated_at):
            matched[movie.movie_id] = MatchedRating(movie, rating.stars, rating.rated_at)
    return ImportResult(tuple(matched.values()), tuple(unmatched))


def _find(rating: ExternalRating, titles: TitleIndex) -> Movie | None:
    key = title_key(rating.title)
    query = f"{rating.title} ({rating.year})" if rating.year else rating.title
    same_title = [
        match.movie for match in titles.search(query, 25) if title_key(match.movie.title) == key
    ]
    if rating.year is None:
        return same_title[0] if len(same_title) == 1 else None
    dated = [
        (abs(movie.year - rating.year), movie)
        for movie in same_title
        if movie.year is not None and abs(movie.year - rating.year) <= YEAR_TOLERANCE
    ]
    return min(dated, key=lambda pair: pair[0])[1] if dated else None


def _is_later(candidate: datetime | None, current: datetime | None) -> bool:
    if candidate is None:
        return False
    return current is None or candidate > current


def read_rows(content: bytes, required: Iterable[str]) -> Iterator[Mapping[str, str]]:
    """Decode a CSV export and check its header before yielding rows."""
    if len(content) > MAX_EXPORT_BYTES:
        raise ImportFormatError("the export is larger than 20 MB")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ImportFormatError("the file is not readable text")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    header = [name.strip() for name in reader.fieldnames or ()]
    missing = [name for name in required if name not in header]
    if missing:
        raise ImportFormatError(f"the file has no {', '.join(missing)} column")
    reader.fieldnames = header
    try:
        for row in reader:
            yield {key: (value or "").strip() for key, value in row.items() if key is not None}
    except csv.Error as error:
        raise ImportFormatError(f"line {reader.line_num}: {error}") from error


def parse_date(text: str) -> datetime | None:
    try:
        return datetime.strptime(text[:10], "%Y-%m-%d").replace(tzinfo=UTC)
    except ValueError:
        return None


def parse_number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None
