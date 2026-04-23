"""Ranking, rating and catalogue-level metrics.

Ranking metrics take ``recommended`` (catalogue rows, best first) and ``relevant`` (the set of
rows the user is known to have liked) and return a value in [0, 1].
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np


def precision_at(recommended: Sequence[int], relevant: Collection[int], k: int) -> float:
    """Share of the first ``k`` slots that hold a relevant movie; short lists are penalised."""
    _check_k(k)
    return sum(1 for item in recommended[:k] if item in relevant) / k


def recall_at(recommended: Sequence[int], relevant: Collection[int], k: int) -> float:
    """Share of the relevant movies found in the first ``k``."""
    _check_k(k)
    if not relevant:
        return 0.0
    return sum(1 for item in recommended[:k] if item in relevant) / len(relevant)


def hit_at(recommended: Sequence[int], relevant: Collection[int], k: int) -> float:
    _check_k(k)
    return float(any(item in relevant for item in recommended[:k]))


def reciprocal_rank(recommended: Sequence[int], relevant: Collection[int], k: int) -> float:
    """One over the position of the first relevant movie."""
    _check_k(k)
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def average_precision(recommended: Sequence[int], relevant: Collection[int], k: int) -> float:
    """Mean of the precision at each relevant position, which rewards early hits."""
    _check_k(k)
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            hits += 1
            total += hits / rank
    return total / min(len(relevant), k)


def ndcg_at(recommended: Sequence[int], gains: Mapping[int, float], k: int) -> float:
    """Normalised discounted cumulative gain with graded relevance."""
    _check_k(k)
    ideal = sorted((gain for gain in gains.values() if gain > 0), reverse=True)[:k]
    if not ideal:
        return 0.0
    achieved = [gains.get(item, 0.0) for item in recommended[:k]]
    return _dcg(achieved) / _dcg(ideal)


def _dcg(gains: Sequence[float]) -> float:
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))


def _check_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be positive")


def rmse(predicted: np.ndarray, actual: np.ndarray) -> float:
    return float(np.sqrt(np.mean((predicted - actual) ** 2)))


def mae(predicted: np.ndarray, actual: np.ndarray) -> float:
    return float(np.mean(np.abs(predicted - actual)))


def catalogue_coverage(lists: Sequence[Sequence[int]], catalogue_size: int) -> float:
    """Share of the catalogue that was recommended to anyone at all."""
    if catalogue_size == 0:
        return 0.0
    return len({item for items in lists for item in items}) / catalogue_size


def gini(lists: Sequence[Sequence[int]], catalogue_size: int) -> float:
    """Concentration of exposure: 0 when every movie is shown equally, 1 when only one is."""
    counts = np.zeros(catalogue_size)
    for items in lists:
        np.add.at(counts, np.asarray(items, dtype=np.int64), 1)
    total = counts.sum()
    if total == 0:
        return 0.0
    ordered = np.sort(counts)
    ranks = np.arange(1, catalogue_size + 1)
    return float((2 * (ranks * ordered).sum() / (catalogue_size * total)) - 1 - 1 / catalogue_size)


def novelty(lists: Sequence[Sequence[int]], popularity: np.ndarray) -> float:
    """Mean self-information of recommended movies in bits.

    ``popularity`` holds the probability that a random user has rated each movie; recommending
    what everyone has already seen scores near zero.
    """
    items = [item for recommended in lists for item in recommended]
    if not items:
        return 0.0
    floor = 1.0 / (len(popularity) * 10)
    return float(np.mean(-np.log2(np.maximum(popularity[items], floor))))


@dataclass(frozen=True, slots=True)
class Estimate:
    """A mean with its confidence interval."""

    mean: float
    low: float
    high: float
    count: int

    def __str__(self) -> str:
        return f"{self.mean:.4f} [{self.low:.4f}, {self.high:.4f}]"


def bootstrap(
    values: Sequence[float], samples: int = 1000, confidence: float = 0.95, seed: int = 0
) -> Estimate:
    """Percentile bootstrap over users.

    Per-user metrics are mostly zeros with a few large values, so a normal-theory interval would
    be misleading.
    """
    data = np.asarray(values, dtype=np.float64)
    if len(data) == 0:
        return Estimate(0.0, 0.0, 0.0, 0)
    generator = np.random.default_rng(seed)
    means = np.array(
        [data[generator.integers(0, len(data), len(data))].mean() for _ in range(samples)]
    )
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return Estimate(float(data.mean()), float(low), float(high), len(data))


def paired_difference(
    first: Sequence[float], second: Sequence[float], samples: int = 1000, seed: int = 0
) -> Estimate:
    """Interval for ``first - second`` on the same users; excluding zero suggests a real gap."""
    if len(first) != len(second):
        raise ValueError("paired comparison needs the same users in both runs")
    return bootstrap(np.subtract(first, second), samples=samples, seed=seed)
