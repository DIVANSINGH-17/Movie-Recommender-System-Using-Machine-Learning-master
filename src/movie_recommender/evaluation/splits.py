"""Dividing ratings into what a model may learn from and what it is judged on."""

from __future__ import annotations

import enum
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from movie_recommender.data.movielens import Interactions
from movie_recommender.exceptions import DataError


class SplitStrategy(enum.StrEnum):
    TEMPORAL = "temporal"
    RANDOM = "random"
    LEAVE_ONE_OUT = "leave-one-out"


@dataclass(frozen=True, slots=True)
class Split:
    train: Interactions
    test: Interactions


def split(
    interactions: Interactions,
    strategy: SplitStrategy = SplitStrategy.TEMPORAL,
    test_share: float = 0.2,
    seed: int = 0,
) -> Split:
    """Hold out part of every user's history.

    The temporal split hides each user's latest ratings, which matches how the system is used:
    predicting what comes next from what came before. A random split leaks the future into
    training and flatters collaborative models, so prefer it only for data without timestamps.
    """
    if not 0 < test_share < 1:
        raise ValueError("test_share must be between 0 and 1")
    if strategy is SplitStrategy.RANDOM:
        order_key = np.random.default_rng(seed).random(len(interactions))
    else:
        if not interactions.has_timestamps:
            raise DataError(f"a {strategy} split needs rating timestamps")
        order_key = interactions.timestamps

    from_end, history = _position_from_end(interactions.users, order_key)
    if strategy is SplitStrategy.LEAVE_ONE_OUT:
        held_out = (from_end == 0) & (history > 1)
    else:
        # Rounding down keeps at least one training rating for every user.
        held_out = from_end < np.floor(history * test_share)
    if not held_out.any():
        raise DataError("no user has enough ratings to hold any out")
    return Split(interactions.select(~held_out), interactions.select(held_out))


def _position_from_end(users: np.ndarray, key: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each rating, how many later ratings its user made, and that user's total."""
    order = np.lexsort((np.arange(len(users)), key, users))
    counts = np.bincount(users)
    ends = np.cumsum(counts)
    from_end = np.empty(len(users), dtype=np.int64)
    from_end[order] = ends[users[order]] - 1 - np.arange(len(users))
    return from_end, counts[users]


def user_folds(interactions: Interactions, folds: int, seed: int = 0) -> Iterator[np.ndarray]:
    """Yield disjoint groups of user indices, for tuning on users the final test never sees."""
    if folds < 2:
        raise ValueError("at least two folds are required")
    active = np.unique(interactions.users)
    if len(active) < folds:
        raise DataError(f"cannot make {folds} folds from {len(active)} users")
    shuffled = np.random.default_rng(seed).permutation(active)
    yield from (np.sort(part) for part in np.array_split(shuffled, folds))
