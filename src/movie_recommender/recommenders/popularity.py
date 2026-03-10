"""Non-personalised ranking by community rating."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Self

import numpy as np

from movie_recommender.catalog import MovieCatalog
from movie_recommender.recommenders.base import Recommender, Seeds


def weighted_rating(
    averages: np.ndarray, counts: np.ndarray, quantile: float = 0.7
) -> np.ndarray:
    """Shrink each average towards the overall mean according to how many votes back it.

    This is the formula IMDb published for its Top 250. ``quantile`` picks the vote count at
    which a movie's own average and the overall mean carry equal weight. Movies without votes
    get the overall mean; if no movie has votes, averages are returned unchanged.
    """
    if not np.any(counts > 0):
        return averages.astype(np.float64)
    overall = np.average(averages, weights=counts)
    pivot = max(float(np.quantile(counts, quantile)), 1.0)
    own_weight = counts / (counts + pivot)
    return own_weight * averages + (1.0 - own_weight) * overall


def recency_factor(years: np.ndarray, reference_year: int, half_life: float) -> np.ndarray:
    """Exponential decay by age; unknown years are treated as one half-life old."""
    age = np.clip(reference_year - years, 0, None)
    return np.where(np.isnan(age), 0.5, 0.5 ** (np.nan_to_num(age) / half_life))


class PopularityRecommender(Recommender):
    """Ranks by weighted rating and ignores seeds.

    Used on its own for visitors with no history, and as a small component of the blend so that
    between two equally relevant movies the better-regarded one wins.
    """

    name = "popularity"

    def __init__(self, scores: np.ndarray) -> None:
        self._scores = scores

    @classmethod
    def fit(cls, catalog: MovieCatalog, quantile: float = 0.7) -> Self:
        return cls(weighted_rating(catalog.vote_averages, catalog.vote_counts, quantile))

    def score(self, seeds: Seeds) -> np.ndarray:
        return self._scores.copy()

    def trending(self, catalog: MovieCatalog, half_life: float = 4.0) -> np.ndarray:
        """Weighted rating discounted by age, relative to the newest film in the catalogue."""
        years = catalog.years
        if np.all(np.isnan(years)):
            return self._scores.copy()
        return self._scores * recency_factor(years, int(np.nanmax(years)), half_life)

    def state(self) -> dict[str, np.ndarray]:
        return {"scores": self._scores}

    @classmethod
    def from_state(cls, state: Mapping[str, np.ndarray]) -> Self:
        return cls(np.asarray(state["scores"], dtype=np.float64))
