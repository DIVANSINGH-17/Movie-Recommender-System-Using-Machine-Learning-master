"""Building the per-movie documents that the content model vectorises."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from movie_recommender.config import FeatureSettings
from movie_recommender.features.text import content_words, entity_tokens
from movie_recommender.models import Movie, ReasonKind

GENRE_PREFIX = "genre_"
KEYWORD_PREFIX = "kw_"
CAST_PREFIX = "cast_"
DIRECTOR_PREFIX = "dir_"


@dataclass(frozen=True, slots=True)
class TagBuilder:
    """Combines a movie's metadata into one weighted token list.

    Weights are applied by repeating tokens, which a term-frequency vectoriser turns into larger
    components. Keywords are emitted both whole (so "time travel" is a precise match) and as
    individual stems (so it still relates to an overview that mentions travelling in time).
    """

    settings: FeatureSettings

    def tokens(self, movie: Movie) -> list[str]:
        s = self.settings
        tokens = content_words(movie.overview, stemmed=s.stem)
        tokens += entity_tokens(movie.genres, GENRE_PREFIX) * s.genre_weight
        tokens += entity_tokens(movie.keywords, KEYWORD_PREFIX) * s.keyword_weight
        if s.keyword_weight:
            tokens += content_words(" ".join(movie.keywords), stemmed=s.stem)
        tokens += entity_tokens(movie.cast[: s.top_cast], CAST_PREFIX) * s.cast_weight
        tokens += entity_tokens(movie.directors, DIRECTOR_PREFIX) * s.director_weight
        return tokens

    def document(self, movie: Movie) -> str:
        return " ".join(self.tokens(movie))

    def documents(self, movies: Iterable[Movie]) -> list[str]:
        return [self.document(movie) for movie in movies]


@dataclass(frozen=True, slots=True)
class SharedFeature:
    """A piece of metadata two movies have in common."""

    kind: ReasonKind
    name: str


def shared_features(first: Movie, second: Movie) -> list[SharedFeature]:
    """What two movies share, in the order a person would find it most telling."""
    pairs: Sequence[tuple[ReasonKind, tuple[str, ...], tuple[str, ...]]] = (
        (ReasonKind.DIRECTOR, first.directors, second.directors),
        (ReasonKind.CAST, first.cast, second.cast),
        (ReasonKind.KEYWORD, first.keywords, second.keywords),
        (ReasonKind.GENRE, first.genres, second.genres),
    )
    shared = []
    for kind, ours, theirs in pairs:
        other = {name.casefold() for name in theirs}
        shared.extend(SharedFeature(kind, name) for name in ours if name.casefold() in other)
    return shared
