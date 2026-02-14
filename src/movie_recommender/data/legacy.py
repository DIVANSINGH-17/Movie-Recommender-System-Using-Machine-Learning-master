"""Import of the ``movie_dict.pkl`` file written by the original notebook.

That file is the only dataset committed to the repository, so supporting it lets the application
run from a fresh clone without downloading the CSVs. It holds only an id, title, year, average
vote and a pre-stemmed bag of words per movie, so recommendations built from it cannot be
filtered by genre or explained by cast.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from movie_recommender.data import parsing
from movie_recommender.exceptions import DataError, DatasetNotFoundError
from movie_recommender.models import Movie

_COLUMNS = ("movie_id", "title", "tags", "year", "vote_average")
_ALLOWED_GLOBALS = {
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
}


@dataclass(frozen=True, slots=True)
class LegacyDataset:
    movies: list[Movie]
    documents: list[str]


class _DataOnlyUnpickler(pickle.Unpickler):
    """Refuses to import anything but numpy scalars.

    Unpickling can run arbitrary code. The legacy file only needs plain containers, so any other
    reference means it is not the file we expect.
    """

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _ALLOWED_GLOBALS:
            raise DataError(f"refusing to load {module}.{name} from a legacy pickle")
        return super().find_class(module, name)


def load_legacy(path: Path) -> LegacyDataset:
    """Read a ``DataFrame.to_dict()`` pickle: a mapping of column to {row label: value}."""
    if not path.is_file():
        raise DatasetNotFoundError(path, "this file ships with the repository")
    try:
        with path.open("rb") as handle:
            columns = _DataOnlyUnpickler(handle).load()
    except (pickle.UnpicklingError, EOFError, AttributeError, ImportError) as error:
        raise DataError(f"{path} is not a readable pickle: {error}") from error

    missing = [c for c in _COLUMNS if not isinstance(columns, dict) or c not in columns]
    if missing:
        raise DataError(f"{path} is missing column(s): {', '.join(missing)}")

    movies: list[Movie] = []
    documents: list[str] = []
    seen: set[int] = set()
    # Row labels have gaps left by dropna, so iterate over the labels instead of counting rows.
    for label, movie_id in columns["movie_id"].items():
        title = parsing.parse_text(columns["title"].get(label))
        document = parsing.parse_text(columns["tags"].get(label))
        if not title or not document or int(movie_id) in seen:
            continue
        seen.add(int(movie_id))
        movies.append(
            Movie(
                movie_id=int(movie_id),
                title=title,
                year=parsing.parse_year(columns["year"].get(label)),
                vote_average=parsing.parse_float(columns["vote_average"].get(label)) or 0.0,
            )
        )
        documents.append(document)
    if not movies:
        raise DataError(f"{path} contains no usable movies")
    return LegacyDataset(movies, documents)
