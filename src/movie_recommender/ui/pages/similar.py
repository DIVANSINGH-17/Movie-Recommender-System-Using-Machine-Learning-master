"""Find films like ones you name, or something between two of them."""

from __future__ import annotations

import streamlit as st

from movie_recommender.exceptions import MovieNotFoundError
from movie_recommender.models import Movie
from movie_recommender.ui import cards, state
from movie_recommender.ui.filters import recommendation_options

MAX_SEEDS = 5


@st.cache_data(show_spinner=False)
def _choices(build_id: str) -> list[int]:
    """Movie ids, best known first. ``build_id`` makes the cache follow the model."""
    engine = state.get_application().recommendations.engine
    ordered = sorted(engine.catalog, key=lambda movie: (-movie.vote_count, movie.title.casefold()))
    return [movie.movie_id for movie in ordered]


def pick_movies(label: str, key: str, limit: int | None = None) -> list[Movie]:
    """A searchable title picker. Options are ids because titles are not unique."""
    engine = state.get_application().recommendations.engine
    chosen = st.multiselect(
        label,
        _choices(engine.build_id),
        format_func=lambda movie_id: engine.catalog.get(movie_id).label,
        max_selections=limit,
        placeholder="Type a title",
        key=key,
    )
    return [engine.catalog.get(movie_id) for movie_id in chosen]


def render() -> None:
    st.title("Find something similar")
    similar, between = st.tabs(["Like these films", "Between two films"])
    with similar:
        _similar()
    with between:
        _between()


def _similar() -> None:
    app = state.get_application()
    seeds = pick_movies("Films you like", "similar-seeds", MAX_SEEDS)
    request = recommendation_options(app.recommendations.engine.catalog, "similar")
    if not seeds:
        st.caption("Pick one film, or several to find what they have in common.")
        return
    items = app.recommendations.similar_to([movie.movie_id for movie in seeds], request)
    cards.recommendation_grid(items, state.current_user(), "similar")


def _between() -> None:
    """Useful when two people each want something different."""
    service = state.get_application().recommendations
    ends = pick_movies("Two films", "between-ends", 2)
    if len(ends) < 2:
        st.caption("Pick two films that seem to have little in common.")
        return
    first, second = ends
    try:
        items = service.between(first.movie_id, second.movie_id, 6)
        path = service.path(first.movie_id, second.movie_id)
    except MovieNotFoundError as error:
        st.error(str(error))
        return
    st.subheader("A bit of both")
    if items:
        cards.recommendation_grid(items, state.current_user(), "between")
    else:
        st.info("These two share nothing that another film also has.")
    if path and len(path.movies) > 2:
        st.subheader("Step by step")
        st.caption(f"Each film resembles the next, from {first.title} to {second.title}.")
        cards.movie_grid(path.movies, state.current_user(), "path")
