"""The in-memory movie catalogue.

Every model in this package works on matrix rows, and row *i* always describes the movie at
position *i* of a ``MovieCatalog``. Keeping that mapping in one class matters: the original
application used a pandas index label as a matrix position, and because rows had been dropped
without resetting the index, later movies were matched against the wrong row.
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import cached_property
from pathlib import Path

import numpy as np

from movie_recommender.exceptions import ArtifactCorruptError, DataError, MovieNotFoundError
from movie_recommender.models import Movie


class MovieCatalog(Sequence[Movie]):
    """An immutable, ordered set of movies with id and title lookup."""

    def __init__(self, movies: Iterable[Movie]) -> None:
        self._movies = tuple(movies)
        self._position_by_id = {movie.movie_id: i for i, movie in enumerate(self._movies)}
        if len(self._position_by_id) != len(self._movies):
            raise DataError("catalogue contains repeated movie ids")
        by_title: defaultdict[str, list[int]] = defaultdict(list)
        for position, movie in enumerate(self._movies):
            by_title[movie.title.casefold()].append(position)
        self._positions_by_title = dict(by_title)

    def __len__(self) -> int:
        return len(self._movies)

    def __getitem__(self, position):
        return self._movies[position]

    def __iter__(self) -> Iterator[Movie]:
        return iter(self._movies)

    def __contains__(self, item: object) -> bool:
        if isinstance(item, Movie):
            return item.movie_id in self._position_by_id
        return item in self._position_by_id

    def position(self, movie_id: int) -> int:
        """Matrix row of a movie id."""
        try:
            return self._position_by_id[movie_id]
        except KeyError:
            raise MovieNotFoundError(movie_id) from None

    def get(self, movie_id: int) -> Movie:
        return self._movies[self.position(movie_id)]

    def with_title(self, title: str, year: int | None = None) -> list[Movie]:
        """Movies with exactly this title, ignoring case, most-voted first."""
        positions = self._positions_by_title.get(title.strip().casefold(), ())
        matches = [self._movies[p] for p in positions]
        if year is not None:
            matches = [movie for movie in matches if movie.year == year]
        return sorted(matches, key=lambda movie: -movie.vote_count)

    @cached_property
    def ids(self) -> np.ndarray:
        return self._frozen([movie.movie_id for movie in self._movies], np.int64)

    @cached_property
    def years(self) -> np.ndarray:
        """Release years, with NaN where unknown."""
        return self._frozen([movie.year or np.nan for movie in self._movies], np.float64)

    @cached_property
    def runtimes(self) -> np.ndarray:
        """Runtimes in minutes, with NaN where unknown."""
        return self._frozen([movie.runtime or np.nan for movie in self._movies], np.float64)

    @cached_property
    def vote_averages(self) -> np.ndarray:
        return self._frozen([movie.vote_average for movie in self._movies], np.float64)

    @cached_property
    def vote_counts(self) -> np.ndarray:
        return self._frozen([movie.vote_count for movie in self._movies], np.float64)

    @cached_property
    def genres(self) -> tuple[str, ...]:
        """Every genre in use, alphabetically."""
        return tuple(sorted({genre for movie in self._movies for genre in movie.genres}))

    @cached_property
    def languages(self) -> tuple[str, ...]:
        return tuple(sorted({movie.language for movie in self._movies if movie.language}))

    @cached_property
    def _positions_by_genre(self) -> dict[str, np.ndarray]:
        return self._group(lambda movie: movie.genres)

    @cached_property
    def _positions_by_person(self) -> dict[str, np.ndarray]:
        return self._group(lambda movie: (*movie.directors, *movie.cast))

    def genre_mask(self, genre: str) -> np.ndarray:
        """Boolean row mask of movies in a genre, matched without regard to case."""
        return self._mask(self._positions_by_genre, genre)

    def person_mask(self, name: str) -> np.ndarray:
        """Boolean row mask of movies someone directed or acted in."""
        return self._mask(self._positions_by_person, name)

    def _group(self, values: Callable[[Movie], Iterable[str]]) -> dict[str, np.ndarray]:
        grouped: defaultdict[str, list[int]] = defaultdict(list)
        for position, movie in enumerate(self._movies):
            for value in {value.casefold() for value in values(movie)}:
                grouped[value].append(position)
        return {name: np.array(positions, np.int64) for name, positions in grouped.items()}

    def _mask(self, groups: dict[str, np.ndarray], key: str) -> np.ndarray:
        mask = np.zeros(len(self), dtype=bool)
        positions = groups.get(key.strip().casefold())
        if positions is not None:
            mask[positions] = True
        return mask

    @staticmethod
    def _frozen(values: list, dtype: type) -> np.ndarray:
        array = np.array(values, dtype=dtype)
        array.setflags(write=False)
        return array

    def save(self, path: Path) -> None:
        """Write as gzipped JSON lines, one movie per line.

        ``mtime=0`` keeps the bytes identical between builds of identical data, so checksums in
        the artifact manifest only change when the catalogue does.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as raw, gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as stream:
            for movie in self._movies:
                line = json.dumps(movie.to_dict(), ensure_ascii=False, separators=(",", ":"))
                stream.write(line.encode("utf-8") + b"\n")

    @classmethod
    def load(cls, path: Path) -> MovieCatalog:
        try:
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                return cls(Movie.from_dict(json.loads(line)) for line in stream)
        except (OSError, EOFError, ValueError, KeyError, TypeError) as error:
            raise ArtifactCorruptError(f"cannot read catalogue {path}: {error}") from error
