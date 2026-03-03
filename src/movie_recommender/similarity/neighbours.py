"""Nearest-neighbour tables.

The original application stored the full pairwise similarity matrix: 4800 x 4800 doubles, about
184 MB, which is why it could never be committed or deployed. Only the strongest neighbours of
each movie matter, so this keeps the top *k* per row and never materialises more than one block
of the full matrix at a time.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from movie_recommender.exceptions import ArtifactCorruptError

NO_NEIGHBOUR = -1

# Receives a dense block of similarities and the first row number of that block.
BlockTransform = Callable[[np.ndarray, int], np.ndarray]


@dataclass(frozen=True, slots=True)
class NeighbourTable:
    """The ``k`` strongest neighbours of each row, strongest first.

    Rows with fewer than ``k`` neighbours are padded with ``NO_NEIGHBOUR`` and a zero score.
    """

    indices: np.ndarray
    scores: np.ndarray

    def __post_init__(self) -> None:
        if self.indices.ndim != 2 or self.indices.shape != self.scores.shape:
            raise ArtifactCorruptError("neighbour indices and scores must be equal 2-D shapes")

    def __len__(self) -> int:
        return self.indices.shape[0]

    @property
    def k(self) -> int:
        return self.indices.shape[1]

    def of(self, row: int, limit: int | None = None) -> list[tuple[int, float]]:
        """Neighbours of one row as ``(row, score)`` pairs."""
        indices, scores = self.indices[row], self.scores[row]
        present = indices != NO_NEIGHBOUR
        pairs = zip(indices[present][:limit], scores[present][:limit], strict=True)
        return [(int(index), float(score)) for index, score in pairs]

    def to_matrix(self) -> sparse.csr_matrix:
        """Row-to-neighbour scores as a sparse square matrix."""
        present = self.indices != NO_NEIGHBOUR
        rows = np.repeat(np.arange(len(self)), present.sum(axis=1))
        return sparse.csr_matrix(
            (self.scores[present], (rows, self.indices[present])), shape=(len(self), len(self))
        )

    def state(self) -> dict[str, np.ndarray]:
        return {"neighbour_indices": self.indices, "neighbour_scores": self.scores}

    @classmethod
    def from_state(cls, state: Mapping[str, np.ndarray]) -> NeighbourTable:
        try:
            return cls(state["neighbour_indices"], state["neighbour_scores"])
        except KeyError as error:
            raise ArtifactCorruptError(f"neighbour table is missing {error}") from error


def build_neighbours(
    vectors: sparse.csr_matrix,
    k: int,
    *,
    min_score: float = 0.0,
    block_size: int = 1024,
    transform: BlockTransform | None = None,
) -> NeighbourTable:
    """Find each row's top ``k`` neighbours by dot product.

    ``vectors`` should have unit rows if cosine similarity is wanted. ``transform`` can adjust a
    block of raw similarities before ranking, for example to discount weakly supported pairs.
    Neighbours scoring ``min_score`` or less are discarded, and a row is never its own neighbour.
    """
    count = vectors.shape[0]
    k = min(k, max(count - 1, 1))
    indices = np.full((count, k), NO_NEIGHBOUR, dtype=np.int32)
    scores = np.zeros((count, k), dtype=np.float32)
    transposed = vectors.T.tocsr()

    for start in range(0, count, block_size):
        stop = min(start + block_size, count)
        block = (vectors[start:stop] @ transposed).toarray()
        if transform is not None:
            block = transform(block, start)
        rows = np.arange(stop - start)
        block[rows, rows + start] = -np.inf

        top = top_k(block, k)
        top_scores = np.take_along_axis(block, top, axis=1)
        accepted = top_scores > min_score
        indices[start:stop] = np.where(accepted, top, NO_NEIGHBOUR)
        scores[start:stop] = np.where(accepted, top_scores, 0.0)
    return NeighbourTable(indices, scores)


def top_k(values: np.ndarray, k: int) -> np.ndarray:
    """Column indices of the ``k`` largest values per row, in descending order.

    Partitioning first keeps this linear in the row length; ties break towards the lower index
    so results are reproducible.
    """
    k = min(k, values.shape[1])
    if k == values.shape[1]:
        candidates = np.tile(np.arange(k), (values.shape[0], 1))
    else:
        candidates = np.argpartition(-values, k - 1, axis=1)[:, :k]
        candidates.sort(axis=1)
    order = np.argsort(-np.take_along_axis(values, candidates, axis=1), axis=1, kind="stable")
    return np.take_along_axis(candidates, order, axis=1)
