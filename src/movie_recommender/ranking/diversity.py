"""Re-ranking so a list is not five versions of the same film."""

from __future__ import annotations

import numpy as np

from movie_recommender.recommenders.hybrid import rescale


def maximal_marginal_relevance(
    relevance: np.ndarray, similarity: np.ndarray, limit: int, diversity: float
) -> np.ndarray:
    """Pick ``limit`` candidates, trading relevance against similarity to earlier picks.

    ``relevance`` has one score per candidate and ``similarity`` is the square candidate matrix.
    ``diversity`` of 0 returns pure relevance order and 1 ignores relevance after the first pick.
    Returns indices into the candidate arrays, in the order they should be shown.
    """
    if not 0 <= diversity <= 1:
        raise ValueError("diversity must be between 0 and 1")
    count = len(relevance)
    limit = min(limit, count)
    if limit <= 0:
        return np.empty(0, dtype=np.int64)
    if diversity == 0:
        return np.argsort(-relevance, kind="stable")[:limit]

    scaled = rescale(relevance)
    closest = np.zeros(count)
    available = np.ones(count, dtype=bool)
    chosen: list[int] = []
    for _ in range(limit):
        # The first pick is always the most relevant one, because nothing is chosen yet.
        penalty = diversity * closest if chosen else 0.0
        value = np.where(available, (1 - diversity) * scaled - penalty, -np.inf)
        best = int(np.argmax(value)) if chosen else int(np.argmax(scaled))
        chosen.append(best)
        available[best] = False
        closest = np.maximum(closest, similarity[best])
    return np.array(chosen, dtype=np.int64)


def intra_list_similarity(similarity: np.ndarray) -> float:
    """Mean similarity between distinct members of a list; lower means more varied."""
    count = len(similarity)
    if count < 2:
        return 0.0
    return float((similarity.sum() - np.trace(similarity)) / (count * (count - 1)))
