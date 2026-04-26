"""Evaluating recommenders on held-out ratings."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from movie_recommender.data.movielens import Interactions
from movie_recommender.evaluation import metrics
from movie_recommender.evaluation.splits import Split
from movie_recommender.log import timed
from movie_recommender.recommenders.base import Seeds, rank_rows

logger = logging.getLogger(__name__)

LIKED_FROM = 4.0
NEUTRAL_STARS = 3.0


class Scorer(Protocol):
    """Anything with a name that scores the catalogue: single models and hybrids alike."""

    name: str

    def score(self, seeds: Seeds) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class UserCase:
    """One user's known history and the later likes a model should find."""

    user: int
    seeds: Seeds
    seen: np.ndarray
    gains: Mapping[int, float]


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    model: str
    k: int
    per_user: dict[str, list[float]]
    coverage: float
    gini: float
    novelty: float
    users: tuple[int, ...] = field(repr=False, default=())

    def estimate(self, metric: str) -> metrics.Estimate:
        return metrics.bootstrap(self.per_user[metric])

    def mean(self, metric: str) -> float:
        values = self.per_user[metric]
        return float(np.mean(values)) if values else 0.0

    def summary(self) -> dict[str, float]:
        return {
            **{name: self.mean(name) for name in self.per_user},
            "coverage": self.coverage,
            "gini": self.gini,
            "novelty": self.novelty,
        }


def stars_to_weight(stars: np.ndarray | float, centre: float = NEUTRAL_STARS) -> np.ndarray:
    """Map stars to a seed weight in [-1, 1], where ``centre`` is neutral."""
    offset = np.asarray(stars, dtype=np.float64) - centre
    return np.where(offset >= 0, offset / (5.0 - centre), offset / (centre - 0.5))


def user_cases(
    split: Split, max_users: int | None = None, seed: int = 0, only: np.ndarray | None = None
) -> Iterator[UserCase]:
    """Users with both training history and at least one liked movie in the test set."""
    train, test = _by_user(split.train), _by_user(split.test)
    candidates = np.array(sorted(train.keys() & test.keys()), dtype=np.int64)
    if only is not None:
        candidates = np.intersect1d(candidates, only)
    eligible = [
        user for user in candidates.tolist() if (test[user][1] >= LIKED_FROM).any()
    ]
    if max_users is not None and len(eligible) > max_users:
        generator = np.random.default_rng(seed)
        eligible = sorted(generator.choice(eligible, max_users, replace=False).tolist())

    for user in eligible:
        items, stars = train[user]
        test_items, test_stars = test[user]
        liked = test_stars >= LIKED_FROM
        gains = {
            int(item): float(star - LIKED_FROM + 1)
            for item, star in zip(test_items[liked], test_stars[liked], strict=True)
        }
        weights = stars_to_weight(stars)
        informative = weights != 0
        yield UserCase(user, Seeds(items[informative], weights[informative]), items, gains)


def _by_user(interactions: Interactions) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    order = np.argsort(interactions.users, kind="stable")
    users, starts = np.unique(interactions.users[order], return_index=True)
    items = np.split(interactions.items[order], starts[1:])
    stars = np.split(interactions.stars[order], starts[1:])
    return {int(u): (i, s) for u, i, s in zip(users, items, stars, strict=True)}


def evaluate(
    model: Scorer,
    split: Split,
    k: int = 10,
    max_users: int | None = 500,
    seed: int = 0,
    only_users: np.ndarray | None = None,
) -> EvaluationResult:
    """Rank the whole catalogue for each user and compare with their held-out likes.

    Every unseen movie is a candidate. Sampling a few negatives per user would be faster but is
    known to change which model appears to win.
    """
    per_user: dict[str, list[float]] = {
        name: [] for name in ("precision", "recall", "ndcg", "map", "mrr", "hit_rate")
    }
    lists: list[list[int]] = []
    users: list[int] = []
    with timed(logger, "evaluation", model=model.name) as details:
        for case in user_cases(split, max_users, seed, only_users):
            ranked = rank_rows(model.score(case.seeds), k, exclude=case.seen).tolist()
            relevant = case.gains.keys()
            per_user["precision"].append(metrics.precision_at(ranked, relevant, k))
            per_user["recall"].append(metrics.recall_at(ranked, relevant, k))
            per_user["ndcg"].append(metrics.ndcg_at(ranked, case.gains, k))
            per_user["map"].append(metrics.average_precision(ranked, relevant, k))
            per_user["mrr"].append(metrics.reciprocal_rank(ranked, relevant, k))
            per_user["hit_rate"].append(metrics.hit_at(ranked, relevant, k))
            lists.append(ranked)
            users.append(case.user)
        details["users"] = len(users)

    item_count = split.train.item_count
    raters = np.bincount(split.train.items, minlength=item_count) / split.train.user_count
    return EvaluationResult(
        model=model.name,
        k=k,
        per_user=per_user,
        coverage=metrics.catalogue_coverage(lists, item_count),
        gini=metrics.gini(lists, item_count),
        novelty=metrics.novelty(lists, raters),
        users=tuple(users),
    )


def compare(
    builders: Mapping[str, Callable[[Interactions], Scorer]], split: Split, **options
) -> list[EvaluationResult]:
    """Fit each model on the training ratings only, evaluate it, and sort by NDCG."""
    results = [evaluate(build(split.train), split, **options) for build in builders.values()]
    return sorted(results, key=lambda result: -result.mean("ndcg"))
