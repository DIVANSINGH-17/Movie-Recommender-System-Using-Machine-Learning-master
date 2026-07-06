"""Turning a rating history into model seeds and a readable taste summary."""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from movie_recommender.catalog import MovieCatalog
from movie_recommender.models import Movie, Rating
from movie_recommender.recommenders.base import Seeds

SECONDS_PER_DAY = 86_400
DEFAULT_HALF_LIFE_DAYS = 730.0
SCALE_MIDPOINT = 3.0
# Pseudo-ratings at the midpoint, so two early ratings do not define someone's average.
CENTRE_PRIOR = 5
# An affinity needs this many ratings' worth of evidence to reach half its raw strength.
AFFINITY_PRIOR = 3.0


def personal_centre(ratings: Sequence[Rating]) -> float:
    """What counts as a neutral rating for this person.

    Someone who gives most films 4 stars means "fine" by it, while for a harsh critic it is high
    praise. The estimate moves from the scale midpoint to their own mean as they rate more.
    """
    total = sum(rating.stars for rating in ratings) + CENTRE_PRIOR * SCALE_MIDPOINT
    return total / (len(ratings) + CENTRE_PRIOR)


def seeds_from_ratings(
    ratings: Sequence[Rating],
    catalog: MovieCatalog,
    now: datetime | None = None,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
) -> Seeds:
    """Weight each rated movie by how far it was from neutral and how recent it is.

    Ratings of films outside the catalogue are skipped; they can appear after an import or when
    a rebuilt catalogue no longer contains a movie.
    """
    moment = now or datetime.now(UTC)
    centre = personal_centre(ratings)
    weights: dict[int, float] = {}
    for rating in ratings:
        if rating.movie_id not in catalog:
            continue
        offset = rating.stars - centre
        span = 5.0 - centre if offset >= 0 else centre - 0.5
        age_days = max((moment - rating.rated_at).total_seconds() / SECONDS_PER_DAY, 0.0)
        # Old favourites keep at least half of their weight: taste drifts, it does not vanish.
        freshness = 0.5 + 0.5 * 0.5 ** (age_days / half_life_days)
        weight = offset / span * freshness if span > 0 else 0.0
        if abs(weight) > 1e-6:
            weights[catalog.position(rating.movie_id)] = weight
    return Seeds.weighted(weights)


@dataclass(frozen=True, slots=True)
class Affinity:
    """How someone feels about a genre, person or decade, relative to their own average."""

    name: str
    count: int
    average: float
    strength: float


@dataclass(frozen=True, slots=True)
class TasteProfile:
    rating_count: int
    average: float
    histogram: tuple[tuple[float, int], ...]
    genres: tuple[Affinity, ...]
    directors: tuple[Affinity, ...]
    actors: tuple[Affinity, ...]
    decades: tuple[Affinity, ...]
    contrarian_picks: tuple[tuple[Movie, float], ...]
    minutes_watched: int

    @property
    def favourite_genres(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.genres if item.strength > 0)[:3]


def summarise(ratings: Sequence[Rating], catalog: MovieCatalog) -> TasteProfile:
    """Describe a rating history."""
    known = [(catalog.get(r.movie_id), r.stars) for r in ratings if r.movie_id in catalog]
    stars = [value for _, value in known]
    average = statistics.fmean(stars) if stars else 0.0
    return TasteProfile(
        rating_count=len(known),
        average=average,
        histogram=_histogram(stars),
        genres=_affinities(known, average, lambda movie: movie.genres, minimum=2),
        directors=_affinities(known, average, lambda movie: movie.directors, minimum=2),
        actors=_affinities(known, average, lambda movie: movie.cast, minimum=2),
        decades=_affinities(
            known, average, lambda movie: (f"{movie.decade}s",) if movie.decade else (), minimum=1
        ),
        contrarian_picks=_contrarian(known),
        minutes_watched=sum(movie.runtime or 0 for movie, _ in known),
    )


def _histogram(stars: Sequence[float]) -> tuple[tuple[float, int], ...]:
    return tuple((step / 2, stars.count(step / 2)) for step in range(1, 11))


def _affinities(
    known: Sequence[tuple[Movie, float]],
    average: float,
    values: Callable[[Movie], Iterable[str]],
    minimum: int,
    limit: int = 10,
) -> tuple[Affinity, ...]:
    grouped: defaultdict[str, list[float]] = defaultdict(list)
    for movie, stars in known:
        for value in values(movie):
            grouped[value].append(stars)
    found = []
    for name, group in grouped.items():
        if len(group) < minimum:
            continue
        mean = statistics.fmean(group)
        confidence = len(group) / (len(group) + AFFINITY_PRIOR)
        found.append(Affinity(name, len(group), mean, (mean - average) * confidence))
    found.sort(key=lambda item: (-item.strength, -item.count, item.name))
    return tuple(found[:limit])


def _contrarian(
    known: Sequence[tuple[Movie, float]], limit: int = 5
) -> tuple[tuple[Movie, float], ...]:
    """Films where this person and the TMDB audience disagree most, in stars."""
    gaps = [
        (movie, stars - movie.vote_average / 2)
        for movie, stars in known
        if movie.vote_average > 0 and movie.vote_count != 1
    ]
    gaps = [(movie, gap) for movie, gap in gaps if abs(gap) >= 1.0]
    gaps.sort(key=lambda pair: -abs(pair[1]))
    return tuple(gaps[:limit])
