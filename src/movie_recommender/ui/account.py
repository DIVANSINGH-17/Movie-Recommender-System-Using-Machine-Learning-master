"""Sidebar for creating a profile, signing in and out."""

from __future__ import annotations

import streamlit as st

from movie_recommender.exceptions import MovieRecommenderError
from movie_recommender.models import User
from movie_recommender.ui import state


def sidebar(user: User | None) -> None:
    with st.sidebar:
        if user is None:
            _signed_out()
        else:
            _signed_in(user)


def _signed_in(user: User) -> None:
    library = state.get_application().library
    st.subheader(user.name)
    st.caption(
        f"{len(library.ratings.of_user(user.user_id))} rated · "
        f"{len(library.watchlist.of_user(user.user_id))} on watchlist"
    )
    token = state.unseen_token()
    if token:
        st.warning("Save this sign-in key. It is shown only once.")
        st.code(token, language=None)
        st.button("I have saved it", on_click=state.acknowledge_token)
    st.button("Sign out", on_click=state.sign_out)


def _signed_out() -> None:
    st.subheader("Your profile")
    st.caption("Rate films to get recommendations that fit you.")
    new, existing = st.tabs(["New", "Sign in"])
    with new, st.form("sign-up", clear_on_submit=True, border=False):
        name = st.text_input("Name", max_chars=60)
        if st.form_submit_button("Create profile"):
            try:
                state.sign_up(name)
            except MovieRecommenderError as error:
                st.error(str(error))
            else:
                st.rerun()
    with existing, st.form("sign-in", border=False):
        token = st.text_input("Sign-in key", type="password")
        if st.form_submit_button("Sign in"):
            if state.sign_in(token):
                st.rerun()
            st.error("That key is not valid or has expired.")
