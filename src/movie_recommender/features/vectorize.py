"""TF-IDF vectorisation with a serialisable state.

scikit-learn's vectoriser is only used through its public parameters, and its fitted state is
stored as a vocabulary and an IDF array. That keeps artifacts readable across library versions
and avoids pickling estimators.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from movie_recommender.exceptions import DataError, NotFittedError


def split_tokens(document: str) -> list[str]:
    """Documents arrive already tokenised, so splitting on spaces is all that is left to do."""
    return document.split()


class TfidfModel:
    """Sublinear TF-IDF with L2-normalised rows, so a dot product is a cosine similarity."""

    def __init__(self, max_features: int = 20_000, min_document_frequency: int = 2) -> None:
        self.max_features = max_features
        self.min_document_frequency = min_document_frequency
        self._vocabulary: list[str] | None = None
        self._idf: np.ndarray | None = None

    @property
    def vocabulary(self) -> list[str]:
        if self._vocabulary is None:
            raise NotFittedError("TfidfModel")
        return self._vocabulary

    @property
    def idf(self) -> np.ndarray:
        if self._idf is None:
            raise NotFittedError("TfidfModel")
        return self._idf

    def fit_transform(self, documents: Sequence[str]) -> sparse.csr_matrix:
        # Small catalogues would lose every rare term to the document-frequency cut.
        min_df = self.min_document_frequency if len(documents) >= 50 else 1
        counter = CountVectorizer(
            tokenizer=split_tokens,
            token_pattern=None,
            lowercase=False,
            max_features=self.max_features,
            min_df=min_df,
        )
        try:
            counts = counter.fit_transform(documents)
        except ValueError as error:
            raise DataError(f"cannot build a vocabulary: {error}") from error
        self._vocabulary = [str(term) for term in counter.get_feature_names_out()]
        document_frequency = np.bincount(counts.indices, minlength=counts.shape[1])
        self._idf = np.log((1 + counts.shape[0]) / (1 + document_frequency)) + 1.0
        return self._weight(counts)

    def transform(self, documents: Sequence[str]) -> sparse.csr_matrix:
        """Vectorise new documents with the fitted vocabulary; unknown terms are ignored."""
        counter = CountVectorizer(
            tokenizer=split_tokens,
            token_pattern=None,
            lowercase=False,
            vocabulary=self.vocabulary,
        )
        return self._weight(counter.transform(documents))

    def _weight(self, counts: sparse.spmatrix) -> sparse.csr_matrix:
        weighted = sparse.csr_matrix(counts, dtype=np.float32, copy=True)
        weighted.data = 1.0 + np.log(weighted.data)
        weighted.data *= self.idf[weighted.indices].astype(np.float32)
        return normalize(weighted, norm="l2", copy=False)

    def state(self) -> dict[str, np.ndarray]:
        return {"vocabulary": np.array(self.vocabulary, dtype=np.str_), "idf": self.idf}

    @classmethod
    def from_state(cls, state: dict[str, np.ndarray]) -> TfidfModel:
        model = cls()
        model._vocabulary = [str(term) for term in state["vocabulary"]]
        model._idf = np.asarray(state["idf"], dtype=np.float64)
        if len(model._vocabulary) != len(model._idf):
            raise DataError("vocabulary and idf lengths differ")
        return model


def top_terms(matrix: sparse.csr_matrix, vocabulary: Sequence[str], row: int, limit: int = 10):
    """The highest-weighted terms of one row as ``(term, weight)`` pairs."""
    vector = matrix.getrow(row)
    order = np.argsort(-vector.data)[:limit]
    return [(vocabulary[vector.indices[i]], float(vector.data[i])) for i in order]
