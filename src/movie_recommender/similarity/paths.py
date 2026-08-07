"""Walking the similarity graph between two movies."""

from __future__ import annotations

import heapq
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from movie_recommender.recommenders.base import rank_rows
from movie_recommender.similarity.neighbours import NeighbourTable


@dataclass(frozen=True, slots=True)
class Path:
    """Rows from start to end, and the similarity of each consecutive pair."""

    rows: tuple[int, ...]
    similarities: tuple[float, ...]

    @property
    def weakest_link(self) -> float:
        return min(self.similarities, default=1.0)


class SimilarityGraph:
    """An undirected graph joining each movie to its nearest neighbours."""

    def __init__(self, table: NeighbourTable) -> None:
        edges: defaultdict[int, dict[int, float]] = defaultdict(dict)
        for row in range(len(table)):
            for other, score in table.of(row):
                # "Is a neighbour of" is not symmetric, but a path should work both ways.
                edges[row][other] = edges[other][row] = max(score, edges[row].get(other, 0.0))
        self._edges = dict(edges)
        self._size = len(table)

    def path(self, start: int, end: int, hop_cost: float = 0.35) -> Path | None:
        """The most natural chain of films from one to the other, or None if disconnected.

        This is Dijkstra's algorithm with ``-log(similarity)`` as distance, which maximises the
        product of similarities. ``hop_cost`` is added per step to discourage long chains of tiny
        moves.
        """
        if start == end:
            return Path((start,), ())
        distance = {start: 0.0}
        previous: dict[int, int] = {}
        settled: set[int] = set()
        queue = [(0.0, start)]
        while queue:
            travelled, row = heapq.heappop(queue)
            if row in settled:
                continue
            if row == end:
                return self._trace(previous, start, end)
            settled.add(row)
            for other, score in self._edges.get(row, {}).items():
                if other in settled:
                    continue
                candidate = travelled + hop_cost - math.log(max(min(score, 1.0), 1e-9))
                if candidate < distance.get(other, math.inf):
                    distance[other] = candidate
                    previous[other] = row
                    heapq.heappush(queue, (candidate, other))
        return None

    def _trace(self, previous: dict[int, int], start: int, end: int) -> Path:
        rows = [end]
        while rows[-1] != start:
            rows.append(previous[rows[-1]])
        rows.reverse()
        scores = tuple(self._edges[a][b] for a, b in zip(rows, rows[1:], strict=False))
        return Path(tuple(rows), scores)

    def communities(self, rounds: int = 20, seed: int = 0) -> np.ndarray:
        """Group movies by weighted label propagation.

        Every movie repeatedly adopts the label carrying the most weight among its neighbours.
        Franchises and tight subgenres settle on a shared label. Returns one label per row,
        numbered from 0 in order of decreasing community size.
        """
        size = self._size
        labels = np.arange(size)
        generator = np.random.default_rng(seed)
        for _ in range(rounds):
            changed = 0
            for row in generator.permutation(size).tolist():
                votes: defaultdict[int, float] = defaultdict(float)
                for other, score in self._edges.get(row, {}).items():
                    votes[int(labels[other])] += score
                if not votes:
                    continue
                best = max(votes, key=lambda label: (votes[label], -label))
                if votes[best] > votes.get(int(labels[row]), 0.0):
                    labels[row] = best
                    changed += 1
            if changed < size * 0.005:
                break
        unique, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
        order = np.argsort(-counts, kind="stable")
        renumbered = np.empty(len(unique), dtype=np.int64)
        renumbered[order] = np.arange(len(unique))
        return renumbered[inverse]


def bridge(first: np.ndarray, second: np.ndarray, limit: int, exclude: np.ndarray) -> np.ndarray:
    """Rows that suit both of two score vectors, for "something between these two films".

    The geometric mean is zero if either side is zero, so a near-copy of one film that has
    nothing to do with the other does not qualify.
    """
    combined = np.sqrt(np.clip(first, 0, None) * np.clip(second, 0, None))
    rows = rank_rows(combined, limit, exclude)
    return rows[combined[rows] > 0]
