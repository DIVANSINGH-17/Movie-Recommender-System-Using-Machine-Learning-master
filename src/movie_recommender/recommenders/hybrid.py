"""Combining several recommenders into one score."""

from __future__ import annotations

import enum
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from movie_recommender.recommenders.base import Recommender, Seeds


class Fusion(enum.StrEnum):
    """How component scores are combined."""

    WEIGHTED = "weighted"
    RANK = "rank"


# Standard constant from the reciprocal rank fusion paper (Cormack et al., 2009).
RRF_CONSTANT = 60


def rescale(scores: np.ndarray) -> np.ndarray:
    """Map finite scores to [0, 1] and leave NaN alone.

    A constant vector carries no preference, so it becomes 0.5 rather than dividing by zero.
    """
    finite = np.isfinite(scores)
    if not finite.any():
        return np.full_like(scores, np.nan, dtype=np.float64)
    low, high = scores[finite].min(), scores[finite].max()
    if high - low < 1e-12:
        return np.where(finite, 0.5, np.nan)
    return np.where(finite, (scores - low) / (high - low), np.nan)


def weighted_blend(vectors: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    """Weighted mean of rescaled scores over the components that have an opinion.

    A movie covered by only some components is judged by those, then pulled slightly towards the
    neutral 0.5 in proportion to the missing weight. Otherwise a film backed by a single
    enthusiastic model would beat one that every model agrees on.
    """
    stacked = np.vstack([rescale(vector) for vector in vectors])
    weight_column = np.asarray(weights, dtype=np.float64)[:, None]
    known = np.isfinite(stacked)
    covered = (known * weight_column).sum(axis=0)
    total = weight_column.sum()
    summed = (np.where(known, stacked, 0.0) * weight_column).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = summed / covered
    confidence = 0.75 + 0.25 * covered / total
    return np.where(covered > 0, 0.5 + (mean - 0.5) * confidence, np.nan)


def reciprocal_rank_fusion(vectors: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    """Combine by rank, which ignores how differently the components' scores are distributed."""
    fused = np.zeros(len(vectors[0]))
    seen = np.zeros(len(vectors[0]), dtype=bool)
    for vector, weight in zip(vectors, weights, strict=True):
        known = np.flatnonzero(np.isfinite(vector))
        order = known[np.argsort(-vector[known], kind="stable")]
        fused[order] += weight / (RRF_CONSTANT + np.arange(1, len(order) + 1))
        seen[known] = True
    return np.where(seen, fused, np.nan)


@dataclass(frozen=True, slots=True)
class Component:
    recommender: Recommender
    weight: float


class HybridRecommender:
    """A weighted set of recommenders.

    This is assembled at load time from whichever models an artifact contains, so it has no state
    of its own and is not a ``Recommender`` subclass.
    """

    name = "hybrid"

    def __init__(self, components: Sequence[Component], fusion: Fusion = Fusion.WEIGHTED) -> None:
        self.components = tuple(c for c in components if c.weight > 0)
        self.fusion = fusion
        if not self.components:
            raise ValueError("a hybrid needs at least one component with a positive weight")

    def component_scores(self, seeds: Seeds) -> dict[str, np.ndarray]:
        return {c.recommender.name: c.recommender.score(seeds) for c in self.components}

    def score(self, seeds: Seeds) -> np.ndarray:
        return self.combine(self.component_scores(seeds))

    def combine(self, scores: Mapping[str, np.ndarray]) -> np.ndarray:
        """Fuse precomputed component scores, skipping components with nothing to say."""
        active = [
            (scores[c.recommender.name], c.weight)
            for c in self.components
            if np.isfinite(scores[c.recommender.name]).any()
        ]
        if not active:
            size = len(next(iter(scores.values())))
            return np.full(size, np.nan)
        vectors, weights = zip(*active, strict=True)
        if self.fusion is Fusion.RANK:
            return reciprocal_rank_fusion(vectors, weights)
        return weighted_blend(vectors, weights)
