"""Declarative checks that a table has the columns the rest of the pipeline relies on."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from movie_recommender.exceptions import SchemaError


@dataclass(frozen=True, slots=True)
class Column:
    """Expectations about one column.

    ``max_missing`` is the largest tolerated share of missing values, and ``check`` receives the
    non-missing values and returns a boolean Series marking the valid ones.
    """

    name: str
    required: bool = True
    numeric: bool = False
    unique: bool = False
    max_missing: float = 1.0
    check: Callable[[pd.Series], pd.Series] | None = None
    check_description: str = "valid"


@dataclass(frozen=True, slots=True)
class TableSchema:
    name: str
    columns: tuple[Column, ...]

    def problems(self, frame: pd.DataFrame) -> list[str]:
        """Describe every violation, rather than stopping at the first."""
        if frame.empty:
            return ["table has no rows"]
        found: list[str] = []
        for column in self.columns:
            if column.name not in frame.columns:
                if column.required:
                    found.append(f"missing column '{column.name}'")
                continue
            found.extend(_column_problems(column, frame[column.name]))
        return found

    def validate(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return ``frame`` unchanged, or raise ``SchemaError`` listing every problem."""
        problems = self.problems(frame)
        if problems:
            raise SchemaError(self.name, problems)
        return frame


def _column_problems(column: Column, values: pd.Series) -> list[str]:
    found = []
    missing = values.isna().mean()
    if missing > column.max_missing:
        found.append(
            f"'{column.name}' is {missing:.0%} empty, at most {column.max_missing:.0%} allowed"
        )
    present = values.dropna()
    if column.numeric:
        converted = pd.to_numeric(present, errors="coerce")
        bad = int(converted.isna().sum())
        if bad:
            found.append(f"'{column.name}' has {bad} non-numeric value(s)")
        present = converted.dropna()
    if column.unique:
        repeated = int(present.duplicated().sum())
        if repeated:
            found.append(f"'{column.name}' has {repeated} repeated value(s)")
    if column.check is not None and not present.empty:
        invalid = int((~column.check(present)).sum())
        if invalid:
            found.append(
                f"'{column.name}' has {invalid} value(s) that are not {column.check_description}"
            )
    return found


def _between(low: float, high: float) -> Callable[[pd.Series], pd.Series]:
    return lambda values: values.between(low, high)


MOVIES_SCHEMA = TableSchema(
    "movies",
    (
        Column("id", numeric=True, max_missing=0.0),
        Column("title", max_missing=0.01),
        Column("overview", max_missing=0.2),
        Column("genres"),
        Column("keywords"),
        Column("release_date", max_missing=0.2),
        Column(
            "vote_average",
            numeric=True,
            check=_between(0, 10),
            check_description="between 0 and 10",
        ),
        Column("vote_count", required=False, numeric=True),
        Column("runtime", required=False, numeric=True),
        Column("popularity", required=False, numeric=True),
        Column("original_language", required=False),
    ),
)

CREDITS_SCHEMA = TableSchema(
    "credits",
    (
        Column("movie_id", numeric=True, max_missing=0.0),
        Column("cast"),
        Column("crew"),
    ),
)

RATINGS_SCHEMA = TableSchema(
    "ratings",
    (
        Column("userId", numeric=True, max_missing=0.0),
        Column("movieId", numeric=True, max_missing=0.0),
        Column(
            "rating",
            numeric=True,
            max_missing=0.0,
            check=_between(0.5, 5),
            check_description="between 0.5 and 5",
        ),
        Column("timestamp", required=False, numeric=True),
    ),
)

LINKS_SCHEMA = TableSchema(
    "links",
    (
        Column("movieId", numeric=True, max_missing=0.0, unique=True),
        Column("tmdbId", numeric=True),
    ),
)
