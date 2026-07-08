"""Choosing which movies to ask a new user about."""

from __future__ import annotations

import numpy as np

from movie_recommender.catalog import MovieCatalog
from movie_recommender.models import Movie
from movie_recommender.recommenders.base import rank_rows
from movie_recommender.recommenders.content import ContentRecommender
from movie_recommender.recommenders.popularity import PopularityRecommender

CANDIDATE_POOL = 400
ENOUGH_RATINGS = 5


class OnboardingSelector:
    """Picks films that are well known yet unlike each other.

    A useful question is one the person can answer and whose answer says something new. Asking
    about recognisable films covers the first part; choosing each film to be far from those
    already asked about covers the second.
    """

    def __init__(
        self, catalog: MovieCatalog, content: ContentRecommender, popularity: PopularityRecommender
    ) -> None:
        self._catalog = catalog
        # Vote count is the best available proxy for "has probably seen it". The bundled legacy
        # dataset has no counts, so fall back to the average.
        familiarity = np.log1p(catalog.vote_counts)
        if not familiarity.any():
            familiarity = popularity.trending(catalog, half_life=25.0)
        self._pool = rank_rows(familiarity, CANDIDATE_POOL)
        self._familiarity = familiarity[self._pool]
        self._similarity = content.similarity(self._pool)

    def questions(
        self, count: int = 12, already_seen: frozenset[int] = frozenset(), seed: int | None = None
    ) -> list[Movie]:
        """Greedy farthest-first selection.

        ``seed`` varies the first film, so asking for different movies gives a different set.
        """
        ids = self._catalog.ids[self._pool]
        available = ~np.isin(ids, list(already_seen))
        if not available.any():
            return []
        weight = self._familiarity / self._familiarity.max()
        choices = np.flatnonzero(available)
        if seed is None:
            first = choices[0]
        else:
            first = np.random.default_rng(seed).choice(choices[:50])

        chosen = [int(first)]
        available[first] = False
        closest = self._similarity[first].copy()
        while len(chosen) < count and available.any():
            novelty = (1.0 - closest) * np.sqrt(weight)
            best = int(np.argmax(np.where(available, novelty, -np.inf)))
            chosen.append(best)
            available[best] = False
            closest = np.maximum(closest, self._similarity[best])
        return [self._catalog[int(self._pool[index])] for index in chosen]


def needs_onboarding(rating_count: int) -> bool:
    return rating_count < ENOUGH_RATINGS
