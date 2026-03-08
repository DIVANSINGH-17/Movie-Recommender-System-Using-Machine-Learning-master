"""Recommendations from what a movie is about and who made it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Self

import numpy as np
from scipy import sparse

from movie_recommender.features.vectorize import TfidfModel
from movie_recommender.recommenders.base import Recommender, Seeds
from movie_recommender.similarity import sparse_state
from movie_recommender.similarity.neighbours import NeighbourTable, build_neighbours

# Disliked films push less than liked films pull: a dislike says "not this one" more reliably
# than it says "nothing that shares a genre with it" (the Rocchio relevance-feedback weighting).
DISLIKE_WEIGHT = 0.35


class ContentRecommender(Recommender):
    """Cosine similarity between a taste vector and each movie's TF-IDF vector."""

    name = "content"

    def __init__(self, vectors: sparse.csr_matrix, tfidf: TfidfModel) -> None:
        self.vectors = vectors
        self.tfidf = tfidf

    @classmethod
    def fit(
        cls, documents: Sequence[str], max_features: int = 20_000, min_document_frequency: int = 2
    ) -> Self:
        tfidf = TfidfModel(max_features, min_document_frequency)
        return cls(tfidf.fit_transform(documents), tfidf)

    def taste_vector(self, seeds: Seeds) -> np.ndarray:
        """Weighted centroid of the seeds, as a unit vector (or zeros)."""
        weights = np.where(seeds.weights < 0, seeds.weights * DISLIKE_WEIGHT, seeds.weights)
        centroid = np.asarray(self.vectors[seeds.positions].T @ weights).ravel()
        length = np.linalg.norm(centroid)
        return centroid / length if length else centroid

    def score(self, seeds: Seeds) -> np.ndarray:
        if not seeds:
            return np.full(self.vectors.shape[0], np.nan)
        return np.asarray(self.vectors @ self.taste_vector(seeds)).ravel()

    def score_text(self, document: str) -> np.ndarray:
        """Score movies against free text prepared like a movie document."""
        query = self.tfidf.transform([document])
        return np.asarray((self.vectors @ query.T).todense()).ravel()

    def similarity(self, rows: np.ndarray) -> np.ndarray:
        """Dense pairwise similarity between a few rows, used for diversification."""
        subset = self.vectors[rows]
        return (subset @ subset.T).toarray()

    def neighbours(self, k: int) -> NeighbourTable:
        return build_neighbours(self.vectors, k)

    def state(self) -> dict[str, np.ndarray]:
        return {**sparse_state.pack(self.vectors, "vectors"), **self.tfidf.state()}

    @classmethod
    def from_state(cls, state: Mapping[str, np.ndarray]) -> Self:
        tfidf = TfidfModel.from_state(
            {"vocabulary": state["vocabulary"], "idf": state["idf"]}
        )
        return cls(sparse_state.unpack(state, "vectors"), tfidf)
