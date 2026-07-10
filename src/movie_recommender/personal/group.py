"""Finding something several people will enjoy together."""

from __future__ import annotations

import enum
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from movie_recommender.recommenders.hybrid import rescale


class GroupStrategy(enum.StrEnum):
    """How individual preferences become a group preference.

    ``AVERAGE`` maximises total enjoyment and may leave one person bored. ``LEAST_MISERY`` ranks
    by the least happy member. ``FAIR`` averages but penalises disagreement.
    """

    AVERAGE = "average"
    LEAST_MISERY = "least-misery"
    FAIR = "fair"


@dataclass(frozen=True, slots=True)
class GroupScores:
    combined: np.ndarray
    members: np.ndarray

    def member_scores(self, row: int) -> tuple[float, ...]:
        """Each member's own 0-1 score for a movie, in the order they were given."""
        return tuple(float(value) for value in self.members[:, row])


def combine_members(
    scores: Sequence[np.ndarray],
    strategy: GroupStrategy = GroupStrategy.FAIR,
    disagreement_penalty: float = 0.75,
    veto_below: float | None = 0.15,
) -> GroupScores:
    """Merge per-person catalogue scores.

    Scores are first converted to percentiles, because a person with a narrow history has a very
    different score distribution from one with hundreds of ratings, and averaging raw values
    would let the wider distribution dominate. A film in the bottom ``veto_below`` share of
    anyone's ranking is removed whatever the strategy.
    """
    if not scores:
        raise ValueError("a group needs at least one member")
    members = np.vstack([percentiles(score) for score in scores])
    # A model with no opinion about a film for one member should neither veto nor promote it.
    filled = np.where(np.isfinite(members), members, 0.5)

    match strategy:
        case GroupStrategy.AVERAGE:
            combined = filled.mean(axis=0)
        case GroupStrategy.LEAST_MISERY:
            # The small average term orders films whose least happy member is equally happy.
            combined = filled.min(axis=0) + 0.01 * filled.mean(axis=0)
        case GroupStrategy.FAIR:
            combined = filled.mean(axis=0) - disagreement_penalty * filled.std(axis=0)
    if veto_below is not None and len(scores) > 1:
        combined = np.where(filled.min(axis=0) < veto_below, np.nan, combined)
    combined = np.where(np.isfinite(members).any(axis=0), combined, np.nan)
    return GroupScores(rescale(combined), filled)


def percentiles(scores: np.ndarray) -> np.ndarray:
    """Rank finite scores into [0, 1], giving tied values the same rank."""
    result = np.full(len(scores), np.nan)
    known = np.flatnonzero(np.isfinite(scores))
    if len(known) == 0:
        return result
    values, inverse, counts = np.unique(scores[known], return_inverse=True, return_counts=True)
    if len(values) == 1:
        result[known] = 0.5
        return result
    last = np.cumsum(counts) - 1
    middle = last - (counts - 1) / 2
    result[known] = middle[inverse] / (len(known) - 1)
    return result
