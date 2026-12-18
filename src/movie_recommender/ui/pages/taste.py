"""What a user's ratings say about them."""

from __future__ import annotations

import streamlit as st

from movie_recommender.models import User
from movie_recommender.personal.profile import TasteProfile
from movie_recommender.ui import cards, charts, state

ENOUGH_FOR_CHARTS = 5


def render() -> None:
    st.title("My taste")
    user = state.current_user()
    if user is None:
        st.info("Create a profile or sign in from the sidebar to see your taste profile.")
        return
    profile = state.get_application().recommendations.taste(user.user_id)
    if profile.rating_count < ENOUGH_FOR_CHARTS:
        st.info(
            f"Rate at least {ENOUGH_FOR_CHARTS} films to see a profile. "
            f"You have rated {profile.rating_count}."
        )
        return
    _headline(profile)
    st.subheader("How you rate")
    charts.rating_histogram(profile.histogram)
    for heading, items, subject in (
        ("Genres", profile.genres, "genre"),
        ("Directors", profile.directors, "director"),
        ("Actors", profile.actors, "actor"),
        ("Decades", profile.decades, "decade"),
    ):
        if items:
            st.subheader(heading)
            charts.affinity_bars(items, subject)
    _contrarian(profile, user)


def _headline(profile: TasteProfile) -> None:
    films, average, hours = st.columns(3)
    films.metric("Films rated", profile.rating_count)
    average.metric("Average rating", f"{profile.average:.1f} ★")
    if profile.minutes_watched:
        hours.metric("Hours watched", f"{profile.minutes_watched // 60:,}")
    if profile.favourite_genres:
        st.write(f"You rate {', '.join(profile.favourite_genres)} above your average.")


def _contrarian(profile: TasteProfile, user: User) -> None:
    if not profile.contrarian_picks:
        return
    st.subheader("Where you disagree with everyone")
    for movie, gap in profile.contrarian_picks:
        direction = "higher" if gap > 0 else "lower"
        st.caption(f"{movie.label}: {abs(gap):.1f} stars {direction} than the TMDB audience")
    cards.movie_grid([movie for movie, _ in profile.contrarian_picks], user, "contrarian")
