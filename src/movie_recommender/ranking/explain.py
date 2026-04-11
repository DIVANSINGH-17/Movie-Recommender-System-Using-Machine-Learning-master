"""Saying why a movie was recommended."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

from movie_recommender.catalog import MovieCatalog
from movie_recommender.features.tags import shared_features
from movie_recommender.models import Movie, Reason, ReasonKind
from movie_recommender.recommenders.base import Seeds

# How telling each kind of overlap is before accounting for how common the value is.
_KIND_WEIGHT = {
    ReasonKind.DIRECTOR: 1.6,
    ReasonKind.CAST: 1.1,
    ReasonKind.KEYWORD: 1.0,
    ReasonKind.GENRE: 0.5,
}
ACCLAIMED_AVERAGE = 7.5
ACCLAIMED_VOTES = 1000
STRONG_COLLABORATIVE_PERCENTILE = 95


class Explainer:
    """Finds the most distinctive things a recommendation shares with its seeds.

    Overlaps are weighted by inverse frequency. Nearly every film is a "Drama", so sharing that
    explains little, while sharing a director with two credits explains a lot.
    """

    def __init__(self, catalog: MovieCatalog) -> None:
        self._catalog = catalog
        frequency: Counter[tuple[ReasonKind, str]] = Counter()
        for movie in catalog:
            for kind, names in _named_features(movie):
                frequency.update((kind, name.casefold()) for name in names)
        self._frequency = frequency

    def explain(
        self,
        position: int,
        seeds: Seeds,
        component_scores: Mapping[str, np.ndarray] | None = None,
        limit: int = 3,
    ) -> tuple[Reason, ...]:
        """The strongest reasons for recommending the movie at ``position``."""
        movie = self._catalog[position]
        reasons = self._overlap_reasons(movie, seeds.liked)
        if component_scores:
            reasons += _collaborative_reason(position, component_scores)
        if movie.vote_average >= ACCLAIMED_AVERAGE and movie.vote_count >= ACCLAIMED_VOTES:
            text = f"Rated {movie.vote_average:.1f} by {movie.vote_count:,} people"
            reasons.append(Reason(ReasonKind.ACCLAIMED, text, 1.0))
        reasons.sort(key=lambda reason: -reason.strength)
        return tuple(_limit_per_kind(reasons, limit))

    def _overlap_reasons(self, movie: Movie, seeds: Seeds) -> list[Reason]:
        strength: defaultdict[tuple[ReasonKind, str], float] = defaultdict(float)
        sources: defaultdict[tuple[ReasonKind, str], list[str]] = defaultdict(list)
        for position, weight in zip(seeds.positions, seeds.weights, strict=True):
            seed = self._catalog[int(position)]
            for feature in shared_features(movie, seed):
                key = (feature.kind, feature.name)
                strength[key] += float(weight) * self._distinctiveness(feature.kind, feature.name)
                sources[key].append(seed.title)
        # Average over seeds so that long histories do not inflate every reason.
        scale = max(len(seeds), 1) ** 0.5
        return [
            Reason(kind, _describe(kind, name, sources[kind, name], len(seeds)), value / scale)
            for (kind, name), value in strength.items()
        ]

    def _distinctiveness(self, kind: ReasonKind, name: str) -> float:
        frequency = self._frequency[kind, name.casefold()]
        rarity = math.log((1 + len(self._catalog)) / (1 + frequency))
        return _KIND_WEIGHT[kind] * rarity


def _named_features(movie: Movie) -> Sequence[tuple[ReasonKind, tuple[str, ...]]]:
    return (
        (ReasonKind.DIRECTOR, movie.directors),
        (ReasonKind.CAST, movie.cast),
        (ReasonKind.KEYWORD, movie.keywords),
        (ReasonKind.GENRE, movie.genres),
    )


def _describe(kind: ReasonKind, name: str, sources: list[str], seed_count: int) -> str:
    phrase = {
        ReasonKind.DIRECTOR: f"Directed by {name}",
        ReasonKind.CAST: f"Features {name}",
        ReasonKind.KEYWORD: f"Also about {name}",
        ReasonKind.GENRE: f"Also {name}",
    }[kind]
    if seed_count <= 1:
        return phrase
    if len(sources) == 1:
        return f"{phrase}, like {sources[0]}"
    return f"{phrase}, like {len(sources)} films you enjoyed"


def _collaborative_reason(position: int, scores: Mapping[str, np.ndarray]) -> list[Reason]:
    """Mention other viewers only when a collaborative model ranks the film near the top."""
    for name in ("item_knn", "factorization"):
        values = scores.get(name)
        if values is None or not np.isfinite(values[position]):
            continue
        cutoff = np.nanpercentile(values, STRONG_COLLABORATIVE_PERCENTILE)
        if values[position] >= cutoff:
            return [Reason(ReasonKind.SIMILAR_VIEWERS, "Liked by viewers with similar taste", 4.0)]
    return []


def _limit_per_kind(reasons: Sequence[Reason], limit: int) -> list[Reason]:
    """Take the strongest reasons, allowing at most two of any one kind."""
    used: Counter[ReasonKind] = Counter()
    kept = []
    for reason in reasons:
        if used[reason.kind] < 2:
            used[reason.kind] += 1
            kept.append(reason)
        if len(kept) == limit:
            break
    return kept
