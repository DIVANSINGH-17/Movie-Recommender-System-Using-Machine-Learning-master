"""Domain types shared by every layer."""

from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

MIN_RATING = 0.5
MAX_RATING = 5.0
RATING_STEP = 0.5


@dataclass(frozen=True, slots=True)
class Movie:
    """One catalogue entry.

    ``vote_average`` is TMDB's 0-10 community score; ratings made by users of this application
    are on a separate 0.5-5 star scale (see ``Rating``).
    """

    movie_id: int
    title: str
    overview: str = ""
    genres: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    cast: tuple[str, ...] = ()
    directors: tuple[str, ...] = ()
    year: int | None = None
    runtime: int | None = None
    vote_average: float = 0.0
    vote_count: int = 0
    popularity: float = 0.0
    language: str = ""

    @property
    def label(self) -> str:
        """Title with year, which is what tells remakes apart."""
        return f"{self.title} ({self.year})" if self.year else self.title

    @property
    def decade(self) -> int | None:
        return self.year // 10 * 10 if self.year else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "movie_id": self.movie_id,
            "title": self.title,
            "overview": self.overview,
            "genres": list(self.genres),
            "keywords": list(self.keywords),
            "cast": list(self.cast),
            "directors": list(self.directors),
            "year": self.year,
            "runtime": self.runtime,
            "vote_average": self.vote_average,
            "vote_count": self.vote_count,
            "popularity": self.popularity,
            "language": self.language,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Movie:
        return cls(
            movie_id=int(data["movie_id"]),
            title=str(data["title"]),
            overview=data.get("overview") or "",
            genres=tuple(data.get("genres") or ()),
            keywords=tuple(data.get("keywords") or ()),
            cast=tuple(data.get("cast") or ()),
            directors=tuple(data.get("directors") or ()),
            year=data.get("year"),
            runtime=data.get("runtime"),
            vote_average=float(data.get("vote_average") or 0.0),
            vote_count=int(data.get("vote_count") or 0),
            popularity=float(data.get("popularity") or 0.0),
            language=data.get("language") or "",
        )


class ReasonKind(enum.StrEnum):
    """Why a movie was recommended."""

    DIRECTOR = "director"
    CAST = "cast"
    GENRE = "genre"
    KEYWORD = "keyword"
    SIMILAR_VIEWERS = "similar_viewers"
    ACCLAIMED = "acclaimed"


@dataclass(frozen=True, slots=True)
class Reason:
    kind: ReasonKind
    text: str
    strength: float = 1.0


@dataclass(frozen=True, slots=True)
class Recommendation:
    movie: Movie
    score: float
    rank: int
    reasons: tuple[Reason, ...] = ()


@dataclass(frozen=True, slots=True)
class Rating:
    """A star rating given by a user of this application."""

    user_id: int
    movie_id: int
    stars: float
    rated_at: datetime

    def __post_init__(self) -> None:
        validate_stars(self.stars)


def validate_stars(stars: float) -> float:
    """Return ``stars`` if it is a half-star step between 0.5 and 5, else raise ValueError."""
    if not MIN_RATING <= stars <= MAX_RATING or (stars / RATING_STEP) % 1:
        raise ValueError(
            f"rating must be between {MIN_RATING} and {MAX_RATING} in steps of {RATING_STEP}, "
            f"got {stars}"
        )
    return float(stars)


@dataclass(frozen=True, slots=True)
class User:
    user_id: int
    name: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class WatchlistEntry:
    movie_id: int
    added_at: datetime
    note: str = ""


@dataclass(frozen=True, slots=True)
class Collection:
    """A named, ordered list of movies curated by a user."""

    collection_id: int
    user_id: int
    name: str
    description: str = ""
    movie_ids: tuple[int, ...] = field(default=())
