"""How the catalogue changes over time and how its genres relate."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from movie_recommender.catalog import MovieCatalog


@dataclass(frozen=True, slots=True)
class GenreSummary:
    genre: str
    movies: int
    average_rating: float
    median_runtime: float | None
    peak_decade: int | None


def _exploded(catalog: MovieCatalog) -> pd.DataFrame:
    """One row per movie and genre."""
    rows = [
        (row, genre, movie.decade, movie.runtime, movie.vote_average, movie.vote_count)
        for row, movie in enumerate(catalog)
        for genre in movie.genres
    ]
    return pd.DataFrame(rows, columns=["row", "genre", "decade", "runtime", "rating", "votes"])


def genre_share_by_decade(catalog: MovieCatalog, minimum_movies: int = 20) -> pd.DataFrame:
    """Share of each decade's films that belong to each genre.

    Shares are per film, so a decade's columns sum to more than one: most films have several
    genres. Decades with too few films are left out because one release would move them by whole
    percentage points.
    """
    frame = _exploded(catalog).dropna(subset=["decade"])
    if frame.empty:
        return pd.DataFrame()
    totals = pd.Series(Counter(movie.decade for movie in catalog if movie.decade)).sort_index()
    totals = totals[totals >= minimum_movies]
    counts = frame.pivot_table(
        index="decade", columns="genre", values="row", aggfunc="count", fill_value=0
    )
    counts = counts.loc[counts.index.isin(totals.index)]
    shares = counts.div(totals.reindex(counts.index), axis=0)
    shares.index = shares.index.astype(int)
    return shares[shares.mean().sort_values(ascending=False).index]


def summarise_genres(catalog: MovieCatalog) -> list[GenreSummary]:
    """Size, vote-weighted rating, typical length and busiest decade of each genre."""
    summaries = []
    for genre, group in _exploded(catalog).groupby("genre"):
        voted = group[group["votes"] > 0]
        average = (
            float(np.average(voted["rating"], weights=voted["votes"]))
            if not voted.empty
            else float(group["rating"].mean())
        )
        runtimes = group["runtime"].dropna()
        decades = group["decade"].dropna()
        summaries.append(
            GenreSummary(
                genre=str(genre),
                movies=len(group),
                average_rating=average,
                median_runtime=float(runtimes.median()) if not runtimes.empty else None,
                peak_decade=int(decades.mode().iloc[0]) if not decades.empty else None,
            )
        )
    return sorted(summaries, key=lambda item: -item.movies)


def genre_affinity(catalog: MovieCatalog, minimum_movies: int = 15) -> pd.DataFrame:
    """How much more often two genres occur together than chance would predict.

    Values are lift: 1 means independent, 2 means twice as often as expected. Raw co-occurrence
    counts would only show that Drama is common.
    """
    genres = [g for g in catalog.genres if catalog.genre_mask(g).sum() >= minimum_movies]
    if not genres:
        return pd.DataFrame()
    membership = np.vstack([catalog.genre_mask(genre) for genre in genres]).astype(np.float64)
    together = membership @ membership.T / len(catalog)
    alone = membership.mean(axis=1)
    lift = together / np.outer(alone, alone)
    np.fill_diagonal(lift, np.nan)
    return pd.DataFrame(lift, index=genres, columns=genres)


def releases_per_year(catalog: MovieCatalog) -> pd.Series:
    """Film counts for every year in range, including years with none."""
    years = catalog.years[~np.isnan(catalog.years)].astype(int)
    if len(years) == 0:
        return pd.Series(dtype=np.int64, name="movies")
    counts = pd.Series(Counter(years.tolist()))
    full_range = range(int(years.min()), int(years.max()) + 1)
    return counts.reindex(full_range, fill_value=0).rename("movies")


def rating_by_runtime(catalog: MovieCatalog, bin_minutes: int = 15) -> pd.DataFrame:
    """Average rating for films of similar length, with the number behind each average."""
    frame = pd.DataFrame({"runtime": catalog.runtimes, "rating": catalog.vote_averages})
    frame = frame[frame["runtime"].between(60, 240) & (frame["rating"] > 0)]
    frame["runtime"] = (frame["runtime"] // bin_minutes * bin_minutes).astype(int)
    grouped = frame.groupby("runtime")["rating"].agg(["mean", "count"])
    return grouped[grouped["count"] >= 10]
