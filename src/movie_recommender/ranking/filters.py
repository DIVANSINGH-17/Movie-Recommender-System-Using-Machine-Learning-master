"""Restricting which movies may be recommended."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from movie_recommender.catalog import MovieCatalog


@dataclass(frozen=True, slots=True)
class MovieFilter:
    """Constraints on recommended movies; an empty filter allows everything.

    ``genres`` must all be present, ``any_genres`` needs at least one match, and
    ``exclude_genres`` rejects on any match. A movie whose year or runtime is unknown fails a
    filter on that field, since showing a three-hour film to someone who asked for under ninety
    minutes is worse than leaving out one we know too little about.
    """

    genres: tuple[str, ...] = ()
    any_genres: tuple[str, ...] = ()
    exclude_genres: tuple[str, ...] = ()
    people: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    min_year: int | None = None
    max_year: int | None = None
    min_runtime: int | None = None
    max_runtime: int | None = None
    min_rating: float | None = None
    min_votes: int | None = None
    exclude_ids: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        for low, high, name in (
            (self.min_year, self.max_year, "year"),
            (self.min_runtime, self.max_runtime, "runtime"),
        ):
            if low is not None and high is not None and low > high:
                raise ValueError(f"minimum {name} {low} is greater than maximum {name} {high}")

    @property
    def is_empty(self) -> bool:
        return self == MovieFilter()

    def mask(self, catalog: MovieCatalog) -> np.ndarray:
        """Boolean array marking the catalogue rows that pass."""
        allowed = np.ones(len(catalog), dtype=bool)
        for genre in self.genres:
            allowed &= catalog.genre_mask(genre)
        if self.any_genres:
            allowed &= _any(catalog.genre_mask(genre) for genre in self.any_genres)
        for genre in self.exclude_genres:
            allowed &= ~catalog.genre_mask(genre)
        for person in self.people:
            allowed &= catalog.person_mask(person)
        if self.languages:
            wanted = {language.casefold() for language in self.languages}
            allowed &= np.array([movie.language.casefold() in wanted for movie in catalog])
        allowed &= _in_range(catalog.years, self.min_year, self.max_year)
        allowed &= _in_range(catalog.runtimes, self.min_runtime, self.max_runtime)
        allowed &= _in_range(catalog.vote_averages, self.min_rating, None)
        allowed &= _in_range(catalog.vote_counts, self.min_votes, None)
        if self.exclude_ids:
            allowed &= ~np.isin(catalog.ids, list(self.exclude_ids))
        return allowed


def _any(masks: Iterable[np.ndarray]) -> np.ndarray:
    return np.logical_or.reduce(list(masks))


def _in_range(values: np.ndarray, low: float | None, high: float | None) -> np.ndarray:
    """Inclusive range test; NaN compares false, so unknown values fail any active bound."""
    allowed = np.ones(len(values), dtype=bool)
    if low is not None:
        allowed &= values >= low
    if high is not None:
        allowed &= values <= high
    return allowed
