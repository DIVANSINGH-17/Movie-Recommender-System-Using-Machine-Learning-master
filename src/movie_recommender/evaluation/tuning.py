"""Choosing blend weights and hyperparameters."""

from __future__ import annotations

import itertools
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from movie_recommender.data.movielens import Interactions
from movie_recommender.evaluation import metrics
from movie_recommender.evaluation.runner import Scorer, evaluate, user_cases
from movie_recommender.evaluation.splits import Split, user_folds
from movie_recommender.recommenders.base import Recommender, rank_rows
from movie_recommender.recommenders.hybrid import Component, Fusion, HybridRecommender

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Trial:
    parameters: dict[str, Any]
    score: float


@dataclass(frozen=True, slots=True)
class TuningResult:
    """Every trial, best first, plus the best one's score on users held out from the search."""

    trials: tuple[Trial, ...]
    validation_score: float

    @property
    def best(self) -> Trial:
        return self.trials[0]


def simplex_grid(components: int, steps: int) -> Iterator[tuple[float, ...]]:
    """All weight vectors that are multiples of ``1/steps`` and sum to one."""
    for dividers in itertools.combinations(range(steps + components - 1), components - 1):
        edges = (-1, *dividers, steps + components - 1)
        yield tuple((b - a - 1) / steps for a, b in itertools.pairwise(edges))


def tune_blend(
    recommenders: Sequence[Recommender],
    split: Split,
    *,
    steps: int = 10,
    k: int = 10,
    max_users: int = 300,
    fusion: Fusion = Fusion.WEIGHTED,
    seed: int = 0,
) -> TuningResult:
    """Exhaustively search blend weights for the highest NDCG.

    Component scores do not depend on the weights, so they are computed once per user and only
    the fusion is repeated. Users are divided in two: one half selects the weights and the other
    reports how well the winner does, which is the number to quote.
    """
    search_users, validation_users = user_folds(split.train, 2, seed)
    grid = [weights for weights in simplex_grid(len(recommenders), steps) if any(weights)]
    blends = {
        weights: HybridRecommender(
            [Component(r, w) for r, w in zip(recommenders, weights, strict=True)], fusion
        )
        for weights in grid
    }

    totals = np.zeros(len(grid))
    seen_users = 0
    for case in user_cases(split, max_users, seed, only=search_users):
        scores = {r.name: r.score(case.seeds) for r in recommenders}
        for index, weights in enumerate(grid):
            ranked = rank_rows(blends[weights].combine(scores), k, exclude=case.seen).tolist()
            totals[index] += metrics.ndcg_at(ranked, case.gains, k)
        seen_users += 1

    averages = totals / max(seen_users, 1)
    names = [r.name for r in recommenders]
    trials = sorted(
        (
            Trial(dict(zip(names, weights, strict=True)), float(score))
            for weights, score in zip(grid, averages, strict=True)
        ),
        key=lambda trial: -trial.score,
    )
    winner = blends[tuple(trials[0].parameters[name] for name in names)]
    validation = evaluate(winner, split, k, max_users, seed, only_users=validation_users)
    logger.info(
        "tuned blend",
        extra={"best": trials[0].parameters, "ndcg": round(validation.mean("ndcg"), 4)},
    )
    return TuningResult(tuple(trials), validation.mean("ndcg"))


def grid_search(
    build: Callable[..., Scorer],
    grid: Mapping[str, Sequence[Any]],
    split: Split,
    *,
    metric: str = "ndcg",
    k: int = 10,
    max_users: int = 300,
    seed: int = 0,
) -> TuningResult:
    """Fit a model for every combination in ``grid`` and rank them by ``metric``.

    ``build`` is called as ``build(train, **parameters)``. The same user division as
    ``tune_blend`` is used so scores from both are comparable.
    """
    if not grid or not all(grid.values()):
        raise ValueError("every parameter in the grid needs at least one value")
    search_users, validation_users = user_folds(split.train, 2, seed)
    train: Interactions = split.train
    best_model: Scorer | None = None
    trials: list[Trial] = []
    for values in itertools.product(*grid.values()):
        parameters = dict(zip(grid, values, strict=True))
        model = build(train, **parameters)
        result = evaluate(model, split, k, max_users, seed, only_users=search_users)
        trial = Trial(parameters, result.mean(metric))
        logger.info("trial", extra={**parameters, metric: round(trial.score, 4)})
        if best_model is None or trial.score > max(t.score for t in trials):
            best_model = model
        trials.append(trial)
    assert best_model is not None
    validation = evaluate(best_model, split, k, max_users, seed, only_users=validation_users)
    ordered = sorted(trials, key=lambda trial: -trial.score)
    return TuningResult(tuple(ordered), validation.mean(metric))
