"""One entry point for every kind of search."""

from __future__ import annotations

import enum
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from movie_recommender.catalog import MovieCatalog
from movie_recommender.config import FeatureSettings
from movie_recommender.features.text import content_words
from movie_recommender.models import Movie
from movie_recommender.recommenders.base import rank_rows
from movie_recommender.recommenders.content import ContentRecommender
from movie_recommender.search.query import parse_query
from movie_recommender.search.titles import TitleIndex, TitleMatch


class SortOrder(enum.StrEnum):
    BEST = "best"
    NEWEST = "newest"
    OLDEST = "oldest"
    RATING = "rating"
    TITLE = "title"
    RUNTIME = "runtime"


@dataclass(frozen=True, slots=True)
class Page:
    """One page of results plus the total, so callers can draw a pager."""

    movies: tuple[Movie, ...]
    total: int
    offset: int
    limit: int

    @property
    def has_more(self) -> bool:
        return self.offset + len(self.movies) < self.total


@dataclass(frozen=True, slots=True)
class Facets:
    """How a result set breaks down, for building filter controls."""

    genres: tuple[tuple[str, int], ...]
    decades: tuple[tuple[int, int], ...]
    languages: tuple[tuple[str, int], ...]


class SearchEngine:
    def __init__(
        self,
        catalog: MovieCatalog,
        content: ContentRecommender,
        quality: np.ndarray,
        features: FeatureSettings,
    ) -> None:
        self._catalog = catalog
        self._content = content
        self._quality = quality
        self._features = features
        self.titles = TitleIndex(catalog)

    def by_title(self, text: str, limit: int = 10) -> list[TitleMatch]:
        return self.titles.search(text, limit)

    def by_plot(self, description: str, limit: int = 10) -> list[tuple[Movie, float]]:
        """Movies whose content matches a free-text description of a story.

        Only words the model has seen can match, so an unfamiliar description returns nothing
        rather than an arbitrary list.
        """
        document = " ".join(content_words(description, stemmed=self._features.stem))
        if not document:
            return []
        scores = self._content.score_text(document)
        rows = rank_rows(scores, limit)
        return [(self._catalog[int(row)], float(scores[row])) for row in rows if scores[row] > 0]

    def browse(
        self,
        query: str = "",
        sort: SortOrder = SortOrder.BEST,
        limit: int = 20,
        offset: int = 0,
    ) -> Page:
        """Run a structured query and return one sorted page."""
        rows = self._matching_rows(query)
        rows.sort(key=self._sort_key(sort))
        window = rows[offset : offset + limit]
        return Page(tuple(self._catalog[row] for row in window), len(rows), offset, limit)

    def facets(self, query: str = "") -> Facets:
        movies = [self._catalog[row] for row in self._matching_rows(query)]
        return Facets(
            genres=_counts(movies, lambda movie: movie.genres),
            decades=tuple(
                sorted(Counter(movie.decade for movie in movies if movie.decade).items())
            ),
            languages=_counts(movies, lambda movie: (movie.language,) if movie.language else ()),
        )

    def _matching_rows(self, query: str) -> list[int]:
        condition = parse_query(query)
        return [row for row, movie in enumerate(self._catalog) if condition.matches(movie)]

    def _sort_key(self, sort: SortOrder) -> Callable[[int], tuple]:
        """Unknown values always sort last, whichever direction the order runs."""
        catalog = self._catalog
        keys: dict[SortOrder, Callable[[int], tuple]] = {
            SortOrder.BEST: lambda row: (-self._quality[row],),
            SortOrder.NEWEST: lambda row: (catalog[row].year is None, -(catalog[row].year or 0)),
            SortOrder.OLDEST: lambda row: (catalog[row].year is None, catalog[row].year or 0),
            SortOrder.RATING: lambda row: (-catalog[row].vote_average, -catalog[row].vote_count),
            SortOrder.TITLE: lambda row: (catalog[row].title.casefold(),),
            SortOrder.RUNTIME: lambda row: (
                catalog[row].runtime is None,
                catalog[row].runtime or 0,
            ),
        }
        return keys[sort]


def _counts(
    movies: Sequence[Movie], values: Callable[[Movie], tuple[str, ...]]
) -> tuple[tuple[str, int], ...]:
    counter = Counter(value for movie in movies for value in values(movie))
    return tuple(sorted(counter.items(), key=lambda item: (-item[1], item[0])))
