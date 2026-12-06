"""Landing page: onboarding for new users, shelves for everyone."""

from __future__ import annotations

import streamlit as st

from movie_recommender.models import User
from movie_recommender.personal.onboarding import ENOUGH_RATINGS
from movie_recommender.service.shelves import HomePage
from movie_recommender.ui import cards, state

CHOICES = {"Loved it": 5.0, "Liked it": 4.0, "It was fine": 3.0, "Disliked it": 1.5}


def render() -> None:
    app = state.get_application()
    user = state.current_user()
    st.title("What should we watch?")
    if user and app.recommendations.needs_onboarding(user.user_id):
        _onboarding(user)

    for shelf in HomePage(app.recommendations).build(user.user_id if user else None):
        st.subheader(shelf.title)
        cards.recommendation_grid(shelf.items, user, f"home-{shelf.key}")

    if app.recommendations.engine.bundle.metadata.get("source") == "legacy":
        st.caption(
            "Running on the bundled dataset, which has no genres, cast or vote counts. Add the "
            "TMDB 5000 CSV files to the data folder and rebuild for better results."
        )


def _onboarding(user: User) -> None:
    """Quick rating of well-known films, with a way past the ones not seen."""
    app = state.get_application()
    done = len(app.library.ratings.of_user(user.user_id))
    st.subheader("Tell us what you think of these")
    st.progress(done / ENOUGH_RATINGS, f"{done} of {ENOUGH_RATINGS} rated")

    seed = st.session_state.setdefault("onboarding_seed", user.user_id)
    movies = app.recommendations.onboarding(user.user_id, 4, seed)
    posters = app.artwork.poster_urls(movies)
    for column, movie, poster in zip(st.columns(4), movies, posters, strict=False):
        with column:
            st.image(poster)
            st.caption(movie.label)
            for label, stars in CHOICES.items():
                st.button(
                    label,
                    key=f"onboarding-{movie.movie_id}-{stars}",
                    on_click=app.library.ratings.rate,
                    args=(user.user_id, movie.movie_id, stars),
                )
    st.button("I haven't seen these", on_click=_show_others)
    st.divider()


def _show_others() -> None:
    st.session_state["onboarding_seed"] += 1
