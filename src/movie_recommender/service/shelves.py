"""Composing a home page out of themed rows."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime

import numpy as np

from movie_recommender.models import Movie, Recommendation
from movie_recommender.personal.profile import TasteProfile, seeds_from_ratings
from movie_recommender.ranking.filters import MovieFilter
from movie_recommender.recommenders.base import Seeds
from movie_recommender.service.engine import Engine
from movie_recommender.service.recommendation import RecommendationService, Request

GEM_MIN_AVERAGE = 7.0
GEM_VOTE_RANGE = (0.35, 0.7)
MIN_SHELF_SIZE = 4


@dataclass(frozen=True, slots=True)
class Shelf:
    key: str
    title: str
    items: tuple[Recommendation, ...]


class HomePage:
    """Builds shelves in priority order, never showing a movie twice."""

    def __init__(self, service: RecommendationService) -> None:
        self._service = service

    def build(
        self, user_id: int | None = None, size: int = 12, today: date | None = None
    ) -> list[Shelf]:
        """Shelves for one user, or general ones for a visitor.

        A shelf left with only a few films after removing repeats is dropped, since a row of two
        looks broken rather than selective.
        """
        engine = self._service.engine
        day = today or datetime.now(UTC).date()
        used: set[int] = set()
        if user_id is not None:
            used |= {rating.movie_id for rating in self._service.library.ratings.of_user(user_id)}
            used |= self._service.library.dismissals.of_user(user_id)

        shelves = []
        for key, title, produce in self._plan(engine, user_id, day):
            items = tuple(produce(MovieFilter(exclude_ids=frozenset(used)), size))
            if len(items) < MIN_SHELF_SIZE:
                continue
            used.update(item.movie.movie_id for item in items)
            shelves.append(Shelf(key, title, items))
        return shelves

    def _plan(
        self, engine: Engine, user_id: int | None, day: date
    ) -> Iterator[tuple[str, str, Callable[[MovieFilter, int], list[Recommendation]]]]:
        if user_id is not None:
            yield from self._personal(engine, user_id)

        yield (
            "trending",
            "Recent favourites",
            lambda allowed, size: engine.select(engine.trending, size, movie_filter=allowed),
        )
        gems = hidden_gem_scores(engine)
        if gems is not None:
            yield (
                "hidden-gems",
                "Hidden gems",
                lambda allowed, size: engine.select(gems, size, movie_filter=allowed),
            )
        genre = genre_of_the_day(engine, day)
        if genre:
            yield (
                f"genre-{genre.casefold().replace(' ', '-')}",
                f"Today's genre: {genre}",
                lambda allowed, size: engine.select(
                    np.where(engine.catalog.genre_mask(genre), engine.quality, np.nan),
                    size,
                    movie_filter=allowed,
                ),
            )
        yield (
            "acclaimed",
            "Highest rated",
            lambda allowed, size: engine.select(
                engine.quality, size, movie_filter=allowed, diversity=0.0
            ),
        )

    def _personal(self, engine: Engine, user_id: int):
        service = self._service
        ratings = service.library.ratings.of_user(user_id)
        seeds = seeds_from_ratings(ratings, engine.catalog)
        if not seeds.liked:
            return
        yield (
            "for-you",
            "Picked for you",
            lambda allowed, size: service.for_user(
                user_id, Request(count=size, movie_filter=allowed)
            ),
        )
        for movie in recent_favourites(engine, seeds, ratings, limit=2):
            # Bound as a default because the lambda runs after the loop has moved on.
            yield (
                f"because-{movie.movie_id}",
                f"Because you liked {movie.title}",
                lambda allowed, size, movie=movie: service.similar_to(
                    [movie.movie_id], Request(count=size, movie_filter=allowed)
                ),
            )
        yield from self._from_taste(service.taste(user_id), engine)

    @staticmethod
    def _from_taste(profile: TasteProfile, engine: Engine):
        """Rows about a favourite director, if there is one with films left to see."""
        for director in profile.directors[:1]:
            if director.strength <= 0:
                continue
            mask = engine.catalog.person_mask(director.name)
            yield (
                "director",
                f"More from {director.name}",
                lambda allowed, size, mask=mask: engine.select(
                    np.where(mask, engine.quality, np.nan),
                    size,
                    movie_filter=allowed,
                    diversity=0.0,
                ),
            )


def recent_favourites(engine: Engine, seeds: Seeds, ratings, limit: int) -> list[Movie]:
    """The best-liked movies among a user's latest twenty ratings."""
    weights = dict(zip(seeds.positions.tolist(), seeds.weights.tolist(), strict=True))
    recent = [
        engine.catalog.position(rating.movie_id)
        for rating in ratings[:20]
        if rating.movie_id in engine.catalog
    ]
    liked = [row for row in recent if weights.get(row, 0.0) > 0.25]
    liked.sort(key=lambda row: -weights[row])
    return [engine.catalog[row] for row in liked[:limit]]


def hidden_gem_scores(engine: Engine) -> np.ndarray | None:
    """Well-rated films with a middling number of votes, or None without vote counts.

    The lower bound on votes leaves out averages that rest on a handful of people.
    """
    counts = engine.catalog.vote_counts
    if not counts.any():
        return None
    low, high = np.quantile(counts, GEM_VOTE_RANGE)
    averages = engine.catalog.vote_averages
    qualifies = (counts >= low) & (counts <= high) & (averages >= GEM_MIN_AVERAGE)
    return np.where(qualifies, averages, np.nan)


def genre_of_the_day(engine: Engine, day: date) -> str | None:
    """Rotate through genres that have enough films, the same one for everybody all day."""
    genres = [
        genre for genre in engine.catalog.genres if engine.catalog.genre_mask(genre).sum() >= 30
    ]
    return genres[day.toordinal() % len(genres)] if genres else None
