"""A loaded model with the indexes derived from it.

An ``Engine`` is immutable once constructed. When a new build is published the service creates
another engine and swaps the reference, so a request that is under way finishes on the model it
started with.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np

from movie_recommender.config import Settings
from movie_recommender.models import Recommendation
from movie_recommender.personal.onboarding import OnboardingSelector
from movie_recommender.pipeline import ModelBundle
from movie_recommender.ranking.diversity import maximal_marginal_relevance
from movie_recommender.ranking.explain import Explainer
from movie_recommender.ranking.filters import MovieFilter
from movie_recommender.recommenders.base import Seeds, rank_rows
from movie_recommender.recommenders.hybrid import HybridRecommender
from movie_recommender.search.engine import SearchEngine
from movie_recommender.similarity.neighbours import NeighbourTable
from movie_recommender.similarity.paths import SimilarityGraph

# Diversification compares candidates pairwise, so the pool grows with the list but is capped.
POOL_FACTOR = 8
MAX_POOL = 400
GRAPH_NEIGHBOURS = 15


class Engine:
    def __init__(self, bundle: ModelBundle, settings: Settings) -> None:
        self.bundle = bundle
        self.catalog = bundle.catalog
        self.settings = settings
        self.quality = bundle.popularity.score(Seeds.empty())
        self.trending = bundle.popularity.trending(bundle.catalog)
        self.search = SearchEngine(bundle.catalog, bundle.content, self.quality, settings.features)
        self.explainer = Explainer(bundle.catalog)

    @property
    def build_id(self) -> str:
        return self.bundle.build_id

    @cached_property
    def hybrid(self) -> HybridRecommender:
        return self.bundle.hybrid(self.settings.model)

    @cached_property
    def neighbours(self) -> NeighbourTable:
        return self.bundle.content.neighbours(GRAPH_NEIGHBOURS)

    @cached_property
    def graph(self) -> SimilarityGraph:
        return SimilarityGraph(self.neighbours)

    @cached_property
    def communities(self) -> np.ndarray:
        return self.graph.communities()

    @cached_property
    def onboarding(self) -> OnboardingSelector:
        return OnboardingSelector(self.catalog, self.bundle.content, self.bundle.popularity)

    def select(
        self,
        scores: np.ndarray,
        count: int,
        *,
        seeds: Seeds | None = None,
        movie_filter: MovieFilter | None = None,
        exclude: np.ndarray | None = None,
        diversity: float | None = None,
        component_scores: dict[str, np.ndarray] | None = None,
    ) -> list[Recommendation]:
        """Apply the shared last steps: filter, diversify, rank and explain."""
        usable = scores.copy()
        if movie_filter is not None and not movie_filter.is_empty:
            usable[~movie_filter.mask(self.catalog)] = np.nan
        diversity = self.settings.model.diversity if diversity is None else diversity

        pool_size = min(max(count * POOL_FACTOR, 50), MAX_POOL) if diversity else count
        pool = rank_rows(usable, max(pool_size, count), exclude)
        if diversity and len(pool) > 1:
            order = maximal_marginal_relevance(
                usable[pool], self.bundle.content.similarity(pool), count, diversity
            )
            pool = pool[order]
        reasons_for = seeds if seeds is not None else Seeds.empty()
        return [
            Recommendation(
                movie=self.catalog[int(row)],
                score=float(usable[row]),
                rank=rank,
                reasons=self.explainer.explain(int(row), reasons_for, component_scores),
            )
            for rank, row in enumerate(pool[:count], start=1)
        ]
