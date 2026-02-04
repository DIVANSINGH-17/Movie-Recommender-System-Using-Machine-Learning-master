"""Reading the source CSV files into validated frames."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from movie_recommender.config import PathSettings
from movie_recommender.data.schema import (
    CREDITS_SCHEMA,
    LINKS_SCHEMA,
    MOVIES_SCHEMA,
    RATINGS_SCHEMA,
    TableSchema,
)
from movie_recommender.exceptions import DataError, DatasetNotFoundError
from movie_recommender.log import timed

logger = logging.getLogger(__name__)

TMDB_HINT = "download the TMDB 5000 Movie Dataset and place both CSV files in the data directory"
MOVIELENS_HINT = "ratings.csv and links.csv come from any MovieLens release that includes links"


@dataclass(frozen=True, slots=True)
class RawTMDB:
    """The two TMDB tables exactly as published."""

    movies: pd.DataFrame
    credits: pd.DataFrame


@dataclass(frozen=True, slots=True)
class RawMovieLens:
    ratings: pd.DataFrame
    links: pd.DataFrame


def read_table(path: Path, schema: TableSchema, hint: str = "") -> pd.DataFrame:
    """Read one CSV, restricted to the columns its schema names."""
    if not path.is_file():
        raise DatasetNotFoundError(path, hint)
    wanted = {column.name for column in schema.columns}
    with timed(logger, "reading table", table=schema.name) as details:
        try:
            frame = pd.read_csv(path, usecols=lambda name: name in wanted, low_memory=False)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
            raise DataError(f"{path} is not a readable CSV file: {error}") from error
        details["rows"] = len(frame)
    return schema.validate(frame)


def load_tmdb(paths: PathSettings) -> RawTMDB:
    return RawTMDB(
        movies=read_table(paths.movies_csv, MOVIES_SCHEMA, TMDB_HINT),
        credits=read_table(paths.credits_csv, CREDITS_SCHEMA, TMDB_HINT),
    )


def has_tmdb(paths: PathSettings) -> bool:
    return paths.movies_csv.is_file() and paths.credits_csv.is_file()


def load_movielens(paths: PathSettings) -> RawMovieLens:
    return RawMovieLens(
        ratings=read_table(paths.ratings_csv, RATINGS_SCHEMA, MOVIELENS_HINT),
        links=read_table(paths.links_csv, LINKS_SCHEMA, MOVIELENS_HINT),
    )


def has_movielens(paths: PathSettings) -> bool:
    return paths.ratings_csv.is_file() and paths.links_csv.is_file()
