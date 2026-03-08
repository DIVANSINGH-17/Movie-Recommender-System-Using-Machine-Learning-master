"""The contract every recommender implements.

A recommender turns *seeds* (movies someone likes or dislikes, with weights) into one score per
catalogue row. "More like this film", "for this user" and "surprise me" are all the same call
with different seeds, and because every model scores the whole catalogue, blending, filtering
and diversification can be written once, on arrays.
"""

from __future__ import annotations

import abc
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import ClassVar, Self

import numpy as np


@dataclass(frozen=True, slots=True)
class Seeds:
    """Catalogue positions with weights in [-1, 1]; negative weights mean "less like this"."""

    positions: np.ndarray
    weights: np.ndarray

    def __post_init__(self) -> None:
        if self.positions.shape != self.weights.shape or self.positions.ndim != 1:
            raise ValueError("seed positions and weights must be 1-D and equally long")

    def __len__(self) -> int:
        return len(self.positions)

    def __bool__(self) -> bool:
        return len(self) > 0

    @property
    def liked(self) -> Seeds:
        keep = self.weights > 0
        return Seeds(self.positions[keep], self.weights[keep])

    @classmethod
    def of(cls, *positions: int) -> Seeds:
        """Equally weighted positive seeds."""
        return cls(np.array(positions, dtype=np.int64), np.ones(len(positions)))

    @classmethod
    def weighted(cls, weights: Mapping[int, float] | Iterable[tuple[int, float]]) -> Seeds:
        items = list(weights.items() if isinstance(weights, Mapping) else weights)
        return cls(
            np.array([position for position, _ in items], dtype=np.int64),
            np.clip(np.array([weight for _, weight in items], dtype=np.float64), -1.0, 1.0),
        )

    @classmethod
    def empty(cls) -> Seeds:
        return cls(np.empty(0, dtype=np.int64), np.empty(0))


class Recommender(abc.ABC):
    """Scores every catalogue row for a set of seeds.

    Scores are only comparable within one call. ``NaN`` means the model has no opinion about a
    movie, which is different from a low score: a film nobody has rated is unknown to a
    collaborative model, not bad.
    """

    name: ClassVar[str]

    @abc.abstractmethod
    def score(self, seeds: Seeds) -> np.ndarray:
        """Return a float array with one entry per catalogue row."""

    @abc.abstractmethod
    def state(self) -> dict[str, np.ndarray]:
        """Arrays that fully describe the fitted model."""

    @classmethod
    @abc.abstractmethod
    def from_state(cls, state: Mapping[str, np.ndarray]) -> Self:
        """Rebuild a fitted model from ``state()`` output."""


def rank_rows(scores: np.ndarray, limit: int, exclude: np.ndarray | None = None) -> np.ndarray:
    """Rows with the highest finite scores, best first."""
    usable = np.where(np.isfinite(scores), scores, -np.inf)
    if exclude is not None and len(exclude):
        usable[exclude] = -np.inf
    limit = min(limit, len(usable))
    if limit <= 0:
        return np.empty(0, dtype=np.int64)
    candidates = np.sort(np.argpartition(-usable, limit - 1)[:limit])
    ordered = candidates[np.argsort(-usable[candidates], kind="stable")]
    return ordered[np.isfinite(usable[ordered])]
