"""Movie cards and the actions available on them."""

from __future__ import annotations

from collections.abc import Sequence

import streamlit as st

from movie_recommender.models import Movie, Recommendation, User
from movie_recommender.storage.events import EventKind
from movie_recommender.ui import state

COLUMNS = 6
STAR_STEPS = [step / 2 for step in range(1, 11)]


def recommendation_grid(
    items: Sequence[Recommendation], user: User | None, key: str, columns: int = COLUMNS
) -> None:
    """Cards with the main reason for each recommendation."""
    if not items:
        st.info("Nothing matches. Try removing a filter.")
        return
    _record_shown(items, user, key)
    captions = [item.reasons[0].text if item.reasons else "" for item in items]
    ranks = [item.rank for item in items]
    _grid([item.movie for item in items], user, key, columns, captions, ranks)


def movie_grid(
    movies: Sequence[Movie], user: User | None, key: str, columns: int = COLUMNS
) -> None:
    if not movies:
        st.info("No movies to show.")
        return
    _grid(movies, user, key, columns, [""] * len(movies), [None] * len(movies))


def _grid(
    movies: Sequence[Movie],
    user: User | None,
    key: str,
    columns: int,
    captions: Sequence[str],
    ranks: Sequence[int | None],
) -> None:
    posters = state.get_application().artwork.poster_urls(movies)
    for start in range(0, len(movies), columns):
        row = st.columns(columns)
        for column, index in zip(
            row, range(start, min(start + columns, len(movies))), strict=False
        ):
            movie = movies[index]
            with column:
                st.image(posters[index])
                st.markdown(f"**{_escape(movie.title)}**")
                facts = [str(movie.year)] if movie.year else []
                if movie.vote_average:
                    facts.append(f"★ {movie.vote_average:.1f}")
                st.caption(" · ".join(facts) or "No details")
                if captions[index]:
                    st.caption(_escape(captions[index]))
                if st.button("Details", key=f"{key}-{movie.movie_id}"):
                    _record(EventKind.OPENED, movie, user, ranks[index])
                    details(movie, user)


@st.dialog("Movie details", width="large")
def details(movie: Movie, user: User | None) -> None:
    app = state.get_application()
    extra = app.artwork.details(movie.movie_id)
    poster, facts = st.columns([1, 2])
    with poster:
        st.image(app.artwork.poster_url(movie, 500))
    with facts:
        st.subheader(_escape(movie.label))
        if extra and extra.tagline:
            st.caption(_escape(extra.tagline))
        overview = movie.overview or (extra.overview if extra else "")
        if overview:
            st.write(_escape(overview))
        for label, values in (
            ("Genres", movie.genres),
            ("Directed by", movie.directors),
            ("Cast", movie.cast[:6]),
        ):
            if values:
                st.markdown(f"**{label}** {_escape(', '.join(values))}")
        if movie.runtime:
            st.markdown(f"**Runtime** {movie.runtime // 60} h {movie.runtime % 60} min")
        if extra and extra.trailer_url:
            st.link_button("Watch trailer", extra.trailer_url)
    if user is None:
        st.info("Create a profile in the sidebar to rate films and keep a watchlist.")
    else:
        _actions(movie, user)


def _actions(movie: Movie, user: User) -> None:
    library = state.get_application().library
    current = library.ratings.stars(user.user_id, movie.movie_id)
    listed = any(e.movie_id == movie.movie_id for e in library.watchlist.of_user(user.user_id))

    stars = st.select_slider(
        "Your rating", STAR_STEPS, value=current or 3.5, format_func=lambda value: f"{value:g} ★"
    )
    rate, watch, hide = st.columns(3)
    if rate.button("Update rating" if current else "Save rating", type="primary"):
        library.ratings.rate(user.user_id, movie.movie_id, stars)
        _finish(f"Rated {movie.title} {stars:g} stars")
    if listed:
        if watch.button("Remove from watchlist"):
            library.watchlist.remove(user.user_id, movie.movie_id)
            _finish(f"Removed {movie.title} from your watchlist")
    elif watch.button("Add to watchlist"):
        library.watchlist.add(user.user_id, movie.movie_id)
        _record(EventKind.SAVED, movie, user, None)
        _finish(f"Added {movie.title} to your watchlist")
    if hide.button("Not interested", help="Stop recommending this film"):
        library.dismissals.dismiss(user.user_id, movie.movie_id)
        _record(EventKind.DISMISSED, movie, user, None)
        _finish(f"{movie.title} will not be recommended again")
    if current and st.button("Remove my rating"):
        library.ratings.remove(user.user_id, movie.movie_id)
        _finish(f"Removed your rating of {movie.title}")


def _finish(message: str) -> None:
    """Close the dialog and refresh the page behind it."""
    state.notify(message)
    st.rerun()


def _record(kind: EventKind, movie: Movie, user: User | None, rank: int | None) -> None:
    app = state.get_application()
    app.library.events.record(
        kind,
        movie.movie_id,
        app.recommendations.engine.build_id,
        user.user_id if user else None,
        rank,
    )


def _record_shown(items: Sequence[Recommendation], user: User | None, key: str) -> None:
    """Count a list once per session: Streamlit reruns the page on every interaction."""
    ids = tuple(item.movie.movie_id for item in items)
    shown = st.session_state.setdefault("shown_lists", {})
    if shown.get(key) == ids:
        return
    shown[key] = ids
    app = state.get_application()
    app.library.events.record_shown(
        user.user_id if user else None, ids, app.recommendations.engine.build_id
    )


def _escape(text: str) -> str:
    """Keep titles such as "*batteries not included" from being read as Markdown."""
    for character in "\\`*_[]<>#$~|:":
        text = text.replace(character, "\\" + character)
    return text
