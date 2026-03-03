"""Flattening CSR matrices into plain arrays so they fit in an ``.npz`` file."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy import sparse

from movie_recommender.exceptions import ArtifactCorruptError

_PARTS = ("data", "indices", "indptr", "shape")


def pack(matrix: sparse.csr_matrix, prefix: str) -> dict[str, np.ndarray]:
    return {
        f"{prefix}_data": matrix.data,
        f"{prefix}_indices": matrix.indices,
        f"{prefix}_indptr": matrix.indptr,
        f"{prefix}_shape": np.array(matrix.shape, dtype=np.int64),
    }


def unpack(state: Mapping[str, np.ndarray], prefix: str) -> sparse.csr_matrix:
    missing = [part for part in _PARTS if f"{prefix}_{part}" not in state]
    if missing:
        raise ArtifactCorruptError(f"matrix '{prefix}' is missing {', '.join(missing)}")
    data, indices, indptr, shape = (state[f"{prefix}_{part}"] for part in _PARTS)
    try:
        matrix = sparse.csr_matrix(
            (data, indices, indptr), shape=tuple(int(size) for size in shape)
        )
        matrix.check_format(full_check=True)
    except ValueError as error:
        raise ArtifactCorruptError(f"matrix '{prefix}' is inconsistent: {error}") from error
    return matrix
