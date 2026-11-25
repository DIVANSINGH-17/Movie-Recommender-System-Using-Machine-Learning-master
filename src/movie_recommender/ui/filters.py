"""Filter controls shared by several pages."""

from __future__ import annotations

import streamlit as st

from movie_recommender.catalog import MovieCatalog
from movie_recommender.ranking.filters import MovieFilter
from movie_recommender.service.recommendation import Mode, Request

SHORTEST, LONGEST = 60, 240


def recommendation_options(catalog: MovieCatalog, key: str, default_count: int = 12) -> Request:
    """Draw the controls and return the request they describe.

    Controls for data the catalogue lacks are left out. The bundled dataset has no genres or
    runtimes, and a filter that can only ever return nothing would look like a fault.
    """
    with st.expander("Filters and options"):
        left, right = st.columns(2)
        with left:
            wanted, unwanted = _genres(catalog, key)
            years = _years(catalog, key)
        with right:
            runtime = _runtime(catalog, key)
            rating = st.slider("Lowest TMDB rating", 0.0, 9.0, 0.0, 0.5, key=f"{key}-rating")
            diversity = st.slider(
                "Variety",
                0.0,
                1.0,
                0.2,
                0.05,
                key=f"{key}-diversity",
                help="Low keeps to the closest matches, high mixes in different kinds of film",
            )
        count = st.select_slider(
            "Number of films", [6, 12, 18, 24, 36], value=default_count, key=f"{key}-count"
        )
        mode = st.segmented_control(
            "Based on",
            list(Mode),
            default=Mode.HYBRID,
            format_func=_MODE_LABELS.__getitem__,
            key=f"{key}-mode",
        )
    return Request(
        count=count,
        diversity=diversity,
        mode=mode or Mode.HYBRID,
        movie_filter=MovieFilter(
            any_genres=tuple(wanted),
            exclude_genres=tuple(unwanted),
            min_year=years[0],
            max_year=years[1],
            min_runtime=runtime[0],
            max_runtime=runtime[1],
            min_rating=rating or None,
        ),
    )


_MODE_LABELS = {
    Mode.HYBRID: "Everything",
    Mode.CONTENT: "Story and cast",
    Mode.COLLABORATIVE: "Similar viewers",
}


def _genres(catalog: MovieCatalog, key: str) -> tuple[list[str], list[str]]:
    if not catalog.genres:
        return [], []
    wanted = st.multiselect("Any of these genres", catalog.genres, key=f"{key}-genres")
    remaining = [genre for genre in catalog.genres if genre not in wanted]
    return wanted, st.multiselect("None of these genres", remaining, key=f"{key}-without")


def _years(catalog: MovieCatalog, key: str) -> tuple[int | None, int | None]:
    """An untouched slider sets no bound, so films of unknown year still qualify."""
    known = [movie.year for movie in catalog if movie.year]
    if not known or min(known) == max(known):
        return None, None
    first, last = min(known), max(known)
    low, high = st.slider("Released", first, last, (first, last), key=f"{key}-years")
    return (low if low > first else None), (high if high < last else None)


def _runtime(catalog: MovieCatalog, key: str) -> tuple[int | None, int | None]:
    if not any(movie.runtime for movie in catalog):
        return None, None
    low, high = st.slider(
        "Runtime in minutes", SHORTEST, LONGEST, (SHORTEST, LONGEST), 10, key=f"{key}-runtime"
    )
    return (low if low > SHORTEST else None), (high if high < LONGEST else None)
