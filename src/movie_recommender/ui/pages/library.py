"""A user's ratings, watchlist, collections and data."""

from __future__ import annotations

import streamlit as st

from movie_recommender.exceptions import MovieRecommenderError
from movie_recommender.models import Collection, User
from movie_recommender.service.recommendation import Request
from movie_recommender.ui import cards, state
from movie_recommender.ui.pages.similar import pick_movies

SERVICES = {None: "Detect", "letterboxd": "Letterboxd", "imdb": "IMDb", "csv": "Plain CSV"}


def render() -> None:
    st.title("My library")
    user = state.current_user()
    if user is None:
        st.info("Create a profile or sign in from the sidebar to keep a library.")
        return
    watchlist, ratings, collections, data = st.tabs(
        ["Watchlist", "Ratings", "Collections", "Import and export"]
    )
    with watchlist:
        _watchlist(user)
    with ratings:
        _ratings(user)
    with collections:
        _collections(user)
    with data:
        _data(user)


def _watchlist(user: User) -> None:
    app = state.get_application()
    entries = app.library.watchlist.of_user(user.user_id)
    movies = app.recommendations.movies([entry.movie_id for entry in entries])
    if not movies:
        st.info("Your watchlist is empty. Open any film and choose Add to watchlist.")
        return
    limit = max((movie.runtime or 0 for movie in movies), default=0)
    if limit:
        available = st.slider("Time available, in minutes", 60, max(limit, 61), max(limit, 61))
        # Films of unknown length stay visible: this narrows a list the user chose themselves.
        movies = [movie for movie in movies if (movie.runtime or 0) <= available]
    cards.movie_grid(movies, user, "watchlist")


def _ratings(user: User) -> None:
    app = state.get_application()
    ratings = app.library.ratings.of_user(user.user_id)
    catalog = app.recommendations.engine.catalog
    rows = [
        {
            "Film": catalog.get(rating.movie_id).label,
            "Stars": rating.stars,
            "TMDB": catalog.get(rating.movie_id).vote_average / 2,
            "Rated": rating.rated_at.date(),
        }
        for rating in ratings
        if rating.movie_id in catalog
    ]
    if not rows:
        st.info("You have not rated anything yet.")
        return
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "Stars": st.column_config.NumberColumn(format="%.1f"),
            "TMDB": st.column_config.NumberColumn(
                "TMDB audience", format="%.1f", help="Converted to the same five-star scale"
            ),
        },
    )


def _collections(user: User) -> None:
    app = state.get_application()
    with st.form("new-collection", clear_on_submit=True):
        name = st.text_input("New collection", max_chars=100)
        description = st.text_input("Description", max_chars=1000)
        if st.form_submit_button("Create"):
            try:
                app.library.collections.create(user.user_id, name, description)
            except MovieRecommenderError as error:
                st.error(str(error))
    collections = app.library.collections.of_user(user.user_id)
    if not collections:
        return
    chosen = st.selectbox(
        "Collection",
        collections,
        format_func=lambda item: f"{item.name} ({len(item.movie_ids)})",
    )
    if chosen is not None:
        _collection(user, chosen)


def _collection(user: User, collection: Collection) -> None:
    app = state.get_application()
    repository = app.library.collections
    key = f"collection-{collection.collection_id}"
    if collection.description:
        st.caption(collection.description)

    additions = pick_movies("Add films", f"{key}-add")
    if additions and st.button("Add", key=f"{key}-confirm"):
        for movie in additions:
            repository.add_movie(user.user_id, collection.collection_id, movie.movie_id)
        state.notify(f"Added {len(additions)} film(s) to {collection.name}")
        st.rerun()

    movies = app.recommendations.movies(collection.movie_ids)
    if movies:
        cards.movie_grid(movies, user, key)
        removed = st.selectbox(
            "Remove a film",
            movies,
            index=None,
            format_func=lambda movie: movie.label,
            key=f"{key}-remove",
        )
        if removed is not None and st.button("Remove", key=f"{key}-remove-confirm"):
            repository.remove_movie(user.user_id, collection.collection_id, removed.movie_id)
            st.rerun()
        st.subheader("Would fit this collection")
        suggestions = app.recommendations.similar_to(
            [movie.movie_id for movie in movies], Request(count=6)
        )
        cards.recommendation_grid(suggestions, user, f"{key}-suggestions")

    with st.popover("Delete collection"):
        st.write(f"Delete {collection.name}? The films stay in the catalogue.")
        if st.button("Delete", key=f"{key}-delete", type="primary"):
            repository.delete(user.user_id, collection.collection_id)
            state.notify(f"Deleted {collection.name}")
            st.rerun()


def _data(user: User) -> None:
    app = state.get_application()
    engine = app.recommendations.engine
    st.subheader("Import ratings")
    st.caption("Upload a ratings export from Letterboxd or IMDb. Ratings made here are kept.")
    upload = st.file_uploader("Export file", ["csv", "zip"])
    service = st.selectbox("Exported from", list(SERVICES), format_func=SERVICES.__getitem__)
    if upload is not None and st.button("Import"):
        try:
            summary = app.library.import_ratings(
                user.user_id, upload.getvalue(), engine.search.titles, service
            )
        except MovieRecommenderError as error:
            st.error(str(error))
        else:
            st.success(
                f"Imported {summary.stored} ratings. {summary.already_rated} were already here."
            )
            missing = summary.result.unmatched
            if missing:
                with st.expander(f"{len(missing)} films are not in this catalogue"):
                    st.dataframe(
                        [{"Film": rating.title, "Year": rating.year} for rating in missing],
                        hide_index=True,
                    )

    st.subheader("Export")
    ratings, watchlist = st.columns(2)
    ratings.download_button(
        "Download ratings",
        app.library.export_ratings(user.user_id, engine.catalog),
        "ratings.csv",
        "text/csv",
    )
    watchlist.download_button(
        "Download watchlist",
        app.library.export_watchlist(user.user_id, engine.catalog),
        "watchlist.csv",
        "text/csv",
    )

    st.subheader("Delete profile")
    confirmation = st.text_input(f"Type {user.name} to delete your profile and all its data")
    if st.button("Delete my profile", disabled=confirmation != user.name):
        app.library.users.delete(user.user_id)
        state.sign_out()
        state.notify("Your profile was deleted")
        st.rerun()
