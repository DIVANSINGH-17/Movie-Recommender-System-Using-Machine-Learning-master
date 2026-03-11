"""Item-based collaborative filtering: people who liked this also liked that."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Self

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

from movie_recommender.data.movielens import Interactions
from movie_recommender.recommenders.base import Recommender, Seeds
from movie_recommender.similarity.neighbours import NeighbourTable, build_neighbours


def centre_by_user(interactions: Interactions) -> sparse.csr_matrix:
    """Items by users, holding each rating's difference from that user's average.

    Centring is what makes the similarity "adjusted cosine": it stops generous raters from making
    every pair of films they rated look alike.
    """
    totals = np.bincount(
        interactions.users, weights=interactions.stars, minlength=interactions.user_count
    )
    counts = np.bincount(interactions.users, minlength=interactions.user_count)
    means = totals / np.maximum(counts, 1)
    centred = interactions.stars - means[interactions.users]
    return sparse.csr_matrix(
        (centred, (interactions.items, interactions.users)),
        shape=(interactions.item_count, interactions.user_count),
    )


class ItemKNNRecommender(Recommender):
    """Sums each candidate's similarity to the seeds, normalised by the evidence available."""

    name = "item_knn"

    def __init__(self, table: NeighbourTable, rated: np.ndarray) -> None:
        self.table = table
        self._rated = rated
        self._similarity = table.to_matrix()

    @classmethod
    def fit(cls, interactions: Interactions, neighbours: int = 50, shrinkage: float = 25.0) -> Self:
        centred = centre_by_user(interactions)
        rated = np.bincount(interactions.items, minlength=interactions.item_count) > 0
        # Centring turns some ratings into exact zeros, so co-rating counts need their own matrix.
        presence = sparse.csr_matrix(
            (np.ones(len(interactions)), (interactions.items, interactions.users)),
            shape=centred.shape,
        )
        presence_t = presence.T.tocsr()

        def shrink(block: np.ndarray, start: int) -> np.ndarray:
            """Discount pairs that few people have rated together."""
            support = (presence[start : start + block.shape[0]] @ presence_t).toarray()
            return block * (support / (support + shrinkage)) if shrinkage else block

        table = build_neighbours(normalize(centred), neighbours, transform=shrink)
        return cls(table, rated)

    def score(self, seeds: Seeds) -> np.ndarray:
        count = len(self.table)
        known = self._rated[seeds.positions] if seeds else np.empty(0, dtype=bool)
        if not known.any():
            return np.full(count, np.nan)
        positions, weights = seeds.positions[known], seeds.weights[known]
        rows = self._similarity[positions]
        total = np.asarray(rows.T @ weights).ravel()
        evidence = np.asarray(rows.T @ np.ones(len(weights))).ravel()
        # The damping constant keeps one weak link from producing a perfect score.
        scores = total / (evidence + 0.1)
        return np.where(evidence > 0, scores, np.nan)

    def state(self) -> dict[str, np.ndarray]:
        return {**self.table.state(), "rated": self._rated}

    @classmethod
    def from_state(cls, state: Mapping[str, np.ndarray]) -> Self:
        return cls(NeighbourTable.from_state(state), np.asarray(state["rated"], dtype=bool))
