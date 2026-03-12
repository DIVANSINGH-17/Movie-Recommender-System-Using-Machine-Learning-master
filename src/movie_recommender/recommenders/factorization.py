"""Matrix factorisation trained by alternating least squares."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

import numpy as np

from movie_recommender.data.movielens import Interactions
from movie_recommender.exceptions import DataError
from movie_recommender.recommenders.base import Recommender, Seeds

logger = logging.getLogger(__name__)

# How many stars above a film's expected rating a full-strength "like" stands for.
STARS_PER_UNIT_WEIGHT = 1.5
BIAS_DAMPING = 10.0


@dataclass(frozen=True, slots=True)
class _Groups:
    """Ratings sorted by one axis, so each user's or item's ratings are one slice."""

    order: np.ndarray
    starts: np.ndarray

    @classmethod
    def by(cls, keys: np.ndarray, count: int) -> _Groups:
        order = np.argsort(keys, kind="stable")
        starts = np.concatenate(([0], np.cumsum(np.bincount(keys, minlength=count))))
        return cls(order, starts)

    def rows(self, group: int) -> np.ndarray:
        return self.order[self.starts[group] : self.starts[group + 1]]


class FactorizationRecommender(Recommender):
    """Predicts a rating as mean + item bias + the dot product of user and item factors.

    ALS solves for all user vectors with the item vectors held fixed, then the reverse. Each
    solve is a small ridge regression with an exact answer, so there is no learning rate to tune
    and a new user can be folded in later with the same equation.
    """

    name = "factorization"

    def __init__(
        self,
        item_factors: np.ndarray,
        item_bias: np.ndarray,
        mean: float,
        regularisation: float,
        rated: np.ndarray,
    ) -> None:
        self.item_factors = item_factors
        self.item_bias = item_bias
        self.mean = mean
        self.regularisation = regularisation
        self._rated = rated

    @classmethod
    def fit(
        cls,
        interactions: Interactions,
        factors: int = 32,
        regularisation: float = 0.08,
        epochs: int = 15,
        seed: int = 7,
        tolerance: float = 1e-4,
    ) -> Self:
        if len(interactions) == 0:
            raise DataError("matrix factorisation needs at least one rating")
        users, items = interactions.users, interactions.items
        mean = float(interactions.stars.mean())
        item_bias = _damped_mean(interactions.stars - mean, items, interactions.item_count)
        user_bias = _damped_mean(
            interactions.stars - mean - item_bias[items], users, interactions.user_count
        )
        residuals = interactions.stars - mean - item_bias[items] - user_bias[users]

        generator = np.random.default_rng(seed)
        item_factors = generator.normal(0, 0.1, (interactions.item_count, factors))
        user_factors = np.zeros((interactions.user_count, factors))
        by_user = _Groups.by(users, interactions.user_count)
        by_item = _Groups.by(items, interactions.item_count)

        previous = np.inf
        for epoch in range(1, epochs + 1):
            _solve_side(user_factors, item_factors, by_user, items, residuals, regularisation)
            _solve_side(item_factors, user_factors, by_item, users, residuals, regularisation)
            predicted = np.einsum("ij,ij->i", user_factors[users], item_factors[items])
            rmse = float(np.sqrt(np.mean((residuals - predicted) ** 2)))
            logger.debug("factorisation epoch", extra={"epoch": epoch, "train_rmse": round(rmse, 4)})
            if previous - rmse < tolerance:
                break
            previous = rmse

        rated = np.bincount(items, minlength=interactions.item_count) > 0
        return cls(item_factors, item_bias, mean, regularisation, rated)

    def fold_in(self, seeds: Seeds) -> np.ndarray:
        """Factor vector of a user who was not in the training data."""
        known = self._rated[seeds.positions]
        factors = self.item_factors[seeds.positions[known]]
        targets = seeds.weights[known] * STARS_PER_UNIT_WEIGHT
        return _ridge(factors, targets, self.regularisation)

    def score(self, seeds: Seeds) -> np.ndarray:
        if not seeds or not self._rated[seeds.positions].any():
            return np.full(len(self.item_bias), np.nan)
        scores = self.mean + self.item_bias + self.item_factors @ self.fold_in(seeds)
        return np.where(self._rated, scores, np.nan)

    def predict(self, history: Seeds, positions: np.ndarray, user_mean: float) -> np.ndarray:
        """Predicted stars for specific movies, given a user's history and average rating."""
        raw = self.item_bias[positions] + self.item_factors[positions] @ self.fold_in(history)
        return np.clip(user_mean + raw, 0.5, 5.0)

    def state(self) -> dict[str, np.ndarray]:
        return {
            "item_factors": self.item_factors.astype(np.float32),
            "item_bias": self.item_bias.astype(np.float32),
            "constants": np.array([self.mean, self.regularisation]),
            "rated": self._rated,
        }

    @classmethod
    def from_state(cls, state: Mapping[str, np.ndarray]) -> Self:
        mean, regularisation = (float(value) for value in state["constants"])
        return cls(
            np.asarray(state["item_factors"], dtype=np.float64),
            np.asarray(state["item_bias"], dtype=np.float64),
            mean,
            regularisation,
            np.asarray(state["rated"], dtype=bool),
        )


def _damped_mean(values: np.ndarray, groups: np.ndarray, count: int) -> np.ndarray:
    """Per-group mean pulled towards zero when a group has few members."""
    totals = np.bincount(groups, weights=values, minlength=count)
    sizes = np.bincount(groups, minlength=count)
    return totals / (sizes + BIAS_DAMPING)


def _ridge(factors: np.ndarray, targets: np.ndarray, regularisation: float) -> np.ndarray:
    """Solve one regularised least-squares problem.

    The penalty scales with the number of ratings, so heavy and light raters are regularised
    alike.
    """
    penalty = regularisation * max(len(targets), 1)
    gram = factors.T @ factors + penalty * np.eye(factors.shape[1])
    return np.linalg.solve(gram, factors.T @ targets)


def _solve_side(
    target: np.ndarray,
    fixed: np.ndarray,
    groups: _Groups,
    other_index: np.ndarray,
    residuals: np.ndarray,
    regularisation: float,
) -> None:
    """Update every row of ``target`` in place, holding ``fixed`` constant."""
    for group in range(len(target)):
        rows = groups.rows(group)
        if len(rows) == 0:
            target[group] = 0.0
            continue
        target[group] = _ridge(fixed[other_index[rows]], residuals[rows], regularisation)
