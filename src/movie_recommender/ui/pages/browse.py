"""Search and browse the whole catalogue."""

from __future__ import annotations

import math

import streamlit as st

from movie_recommender.analytics.people import describe_person
from movie_recommender.exceptions import QuerySyntaxError
from movie_recommender.search.engine import SortOrder
from movie_recommender.ui import cards, state

PAGE_SIZE = 24
SORT_LABELS = {
    SortOrder.BEST: "Best regarded",
    SortOrder.NEWEST: "Newest",
    SortOrder.OLDEST: "Oldest",
    SortOrder.RATING: "TMDB rating",
    SortOrder.TITLE: "Title",
    SortOrder.RUNTIME: "Shortest",
}
QUERY_HELP = (
    'Combine words with filters: genre:comedy, director:nolan, cast:"tom hanks", '
    "year:1990..1999, rating:>=7.5, runtime:<100. Put - before a filter to exclude it."
)


def render() -> None:
    st.title("Browse")
    by_filter, by_plot, by_person = st.tabs(["Search", "Describe the plot", "People"])
    with by_filter:
        _structured()
    with by_plot:
        _plot()
    with by_person:
        _person()


def _structured() -> None:
    search = state.get_application().recommendations.engine.search
    text, order = st.columns([3, 1])
    query = text.text_input(
        "Search", placeholder="heist year:>=2000 -genre:horror", help=QUERY_HELP
    )
    sort = order.selectbox("Sort by", list(SortOrder), format_func=SORT_LABELS.__getitem__)

    # A new search has to start on page one, or it could open past its last result.
    signature = (query, sort)
    if st.session_state.get("browse-signature") != signature:
        st.session_state["browse-signature"] = signature
        st.session_state["browse-page"] = 1
    page = st.session_state["browse-page"]
    try:
        results = search.browse(query, sort, PAGE_SIZE, (page - 1) * PAGE_SIZE)
    except QuerySyntaxError as error:
        st.error(f"{error}")
        st.code(f"{query}\n{' ' * error.position}^", language=None)
        return

    if not results.total:
        _suggest_titles(query)
        return
    st.caption(f"{results.total:,} films")
    cards.movie_grid(results.movies, state.current_user(), "browse")
    pages = math.ceil(results.total / PAGE_SIZE)
    if pages > 1:
        st.number_input(f"Page (of {pages})", 1, pages, key="browse-page")


def _suggest_titles(query: str) -> None:
    """Structured search is exact, so fall back to titles that look alike."""
    search = state.get_application().recommendations.engine.search
    matches = [match.movie for match in search.by_title(query, 6)]
    if not matches:
        st.info("Nothing matches this search.")
        return
    st.info("No exact matches. Did you mean one of these?")
    cards.movie_grid(matches, state.current_user(), "browse-suggestions")


def _plot() -> None:
    description = st.text_area(
        "What happens in it?",
        placeholder="An astronaut is stranded alone and has to grow food to survive",
        max_chars=2000,
    )
    if not description.strip():
        return
    search = state.get_application().recommendations.engine.search
    matches = search.by_plot(description, 12)
    if not matches:
        st.info("None of these words appear in the catalogue. Try describing it differently.")
        return
    cards.movie_grid([movie for movie, _ in matches], state.current_user(), "plot")


def _person() -> None:
    engine = state.get_application().recommendations.engine
    name = st.text_input("Director or actor", placeholder="Greta Gerwig")
    if not name.strip():
        return
    person = describe_person(engine.catalog, name)
    if person is None:
        st.info(f"Nobody called {name} is credited in this catalogue.")
        return
    st.subheader(person.name)
    years = person.years_active
    facts = [f"{years[0]}-{years[1]}"] if years else []
    if person.genres:
        facts.append(", ".join(genre for genre, _ in person.genres[:3]))
    if person.average_rating:
        facts.append(f"★ {person.average_rating:.1f} on average")
    st.caption(" · ".join(facts))
    user = state.current_user()
    if person.directed:
        st.markdown("**Directed**")
        cards.movie_grid(person.directed, user, "directed")
    if person.acted_in:
        st.markdown("**Appeared in**")
        cards.movie_grid(person.acted_in, user, "acted")
    if person.collaborators:
        names = ", ".join(f"{other} ({count})" for other, count in person.collaborators)
        st.markdown(f"**Often works with** {names}")
