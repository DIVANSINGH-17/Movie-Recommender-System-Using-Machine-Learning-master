"""MovieLens ratings, translated to catalogue positions.

TMDB 5000 has no per-user ratings, so collaborative models are trained on MovieLens. Its
``links.csv`` maps MovieLens ids to TMDB ids; ratings for films outside the catalogue are dropped.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from movie_recommender.catalog import MovieCatalog
from movie_recommender.data.loader import RawMovieLens
from movie_recommender.exceptions import DataError

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Interactions:
    """Ratings as parallel arrays.

    ``users`` are dense indices from 0, ``items`` are catalogue positions, ``stars`` are on the
    0.5-5 scale and ``timestamps`` are Unix seconds (all zero when the source had none).
    """

    users: np.ndarray
    items: np.ndarray
    stars: np.ndarray
    timestamps: np.ndarray
    user_count: int
    item_count: int

    def __post_init__(self) -> None:
        lengths = {len(self.users), len(self.items), len(self.stars), len(self.timestamps)}
        if len(lengths) != 1:
            raise DataError("interaction arrays have different lengths")

    def __len__(self) -> int:
        return len(self.stars)

    @property
    def has_timestamps(self) -> bool:
        return bool(np.any(self.timestamps))

    @property
    def density(self) -> float:
        cells = self.user_count * self.item_count
        return len(self) / cells if cells else 0.0

    def matrix(self) -> sparse.csr_matrix:
        """Users by items, with stars as values."""
        return sparse.csr_matrix(
            (self.stars, (self.users, self.items)), shape=(self.user_count, self.item_count)
        )

    def select(self, mask: np.ndarray) -> Interactions:
        """A subset of ratings that keeps the same user and item numbering."""
        return Interactions(
            users=self.users[mask],
            items=self.items[mask],
            stars=self.stars[mask],
            timestamps=self.timestamps[mask],
            user_count=self.user_count,
            item_count=self.item_count,
        )


def build_interactions(
    raw: RawMovieLens,
    catalog: MovieCatalog,
    min_user_ratings: int = 5,
    min_movie_ratings: int = 3,
) -> Interactions:
    """Map ratings onto the catalogue and drop users and movies with too little evidence."""
    links = raw.links.dropna(subset=["tmdbId"]).drop_duplicates("movieId")
    tmdb_ids = dict(
        zip(links["movieId"].astype(np.int64), links["tmdbId"].astype(np.int64), strict=True)
    )
    positions = {int(movie_id): position for position, movie_id in enumerate(catalog.ids)}

    item = raw.ratings["movieId"].map(tmdb_ids).map(positions)
    frame = pd.DataFrame(
        {
            "user": raw.ratings["userId"],
            "item": item,
            "stars": raw.ratings["rating"].astype(np.float64),
            "timestamp": raw.ratings["timestamp"] if "timestamp" in raw.ratings else 0,
        }
    ).dropna(subset=["item"])
    frame["item"] = frame["item"].astype(np.int64)
    # Two MovieLens entries can link to one TMDB film; keep the user's most recent opinion.
    frame = frame.sort_values("timestamp", kind="stable").drop_duplicates(
        ["user", "item"], keep="last"
    )
    matched = len(frame)
    frame = _prune(frame, min_user_ratings, min_movie_ratings)
    if frame.empty:
        raise DataError("no MovieLens ratings overlap with the catalogue")

    users, _ = pd.factorize(frame["user"], sort=True)
    interactions = Interactions(
        users=users.astype(np.int64),
        items=frame["item"].to_numpy(np.int64),
        stars=frame["stars"].to_numpy(np.float64),
        timestamps=frame["timestamp"].fillna(0).to_numpy(np.int64),
        user_count=int(users.max()) + 1,
        item_count=len(catalog),
    )
    logger.info(
        "mapped ratings",
        extra={
            "source": len(raw.ratings),
            "matched": matched,
            "kept": len(interactions),
            "users": interactions.user_count,
        },
    )
    return interactions


def _prune(frame: pd.DataFrame, min_user: int, min_movie: int) -> pd.DataFrame:
    """Repeat both cuts until stable, since removing movies can push users below their minimum."""
    while not frame.empty:
        user_sizes = frame.groupby("user")["item"].transform("size")
        item_sizes = frame.groupby("item")["user"].transform("size")
        keep = (user_sizes >= min_user) & (item_sizes >= min_movie)
        if keep.all():
            break
        frame = frame[keep]
    return frame
