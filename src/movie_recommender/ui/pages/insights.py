"""Statistics about the catalogue itself."""

from __future__ import annotations

from collections import Counter

import streamlit as st

from movie_recommender.analytics import people, trends
from movie_recommender.data.quality import assess
from movie_recommender.service.engine import Engine
from movie_recommender.ui import charts, state

COMMUNITIES_SHOWN = 12
COMMUNITY_SIZES = (4, 60)


def render() -> None:
    engine = state.get_application().recommendations.engine
    st.title("Catalogue insights")
    releases, genres, credits, groups, quality = st.tabs(
        ["Releases", "Genres", "People", "Clusters", "Data quality"]
    )
    with releases:
        _releases(engine)
    with genres:
        _genres(engine)
    with credits:
        _people(engine)
    with groups:
        _clusters(engine)
    with quality:
        _quality(engine)


def _releases(engine: Engine) -> None:
    st.subheader("Films per release year")
    charts.releases(trends.releases_per_year(engine.catalog))
    by_runtime = trends.rating_by_runtime(engine.catalog)
    if not by_runtime.empty:
        st.subheader("Do longer films rate higher?")
        charts.rating_by_runtime(by_runtime)
        st.caption(
            "Long films are expensive and mostly made by established directors, so this shows "
            "which films get to be long, not that length improves them."
        )


def _genres(engine: Engine) -> None:
    if not engine.catalog.genres:
        st.info("The bundled dataset has no genres.")
        return
    shares = trends.genre_share_by_decade(engine.catalog)
    if not shares.empty:
        st.subheader("Share of films in each genre, by decade")
        charts.genre_trends(shares)
    st.subheader("Which genres go together")
    charts.genre_pairs(trends.genre_affinity(engine.catalog))
    st.subheader("Genres at a glance")
    st.dataframe(
        [
            {
                "Genre": item.genre,
                "Films": item.movies,
                "Rating": item.average_rating,
                "Typical runtime": item.median_runtime,
                "Busiest decade": f"{item.peak_decade}s" if item.peak_decade else None,
            }
            for item in trends.summarise_genres(engine.catalog)
        ],
        hide_index=True,
        column_config={
            "Rating": st.column_config.NumberColumn(format="%.2f"),
            "Typical runtime": st.column_config.NumberColumn(format="%d min"),
        },
    )


def _people(engine: Engine) -> None:
    directors = people.top_directors(engine.catalog)
    if not directors:
        st.info("The bundled dataset has no credits.")
        return
    left, right = st.columns(2)
    with left:
        st.subheader("Best-rated directors")
        st.caption("With at least four films in the catalogue")
        st.dataframe(
            [{"Director": n, "Films": c, "Average": a} for n, c, a in directors],
            hide_index=True,
            column_config={"Average": st.column_config.NumberColumn(format="%.2f")},
        )
    with right:
        st.subheader("Frequent co-stars")
        st.caption("Both among the first five billed")
        st.dataframe(
            [
                {"Actor": first, "With": second, "Films": count}
                for first, second, count in people.frequent_pairs(engine.catalog)
            ],
            hide_index=True,
        )


def _clusters(engine: Engine) -> None:
    """Groups found by similarity alone, which tend to be franchises and subgenres."""
    st.caption("Films that are each other's closest matches, found without using their genres.")
    if not st.toggle("Find clusters", help="Takes a few seconds the first time"):
        return
    labels = engine.communities
    sizes = Counter(labels.tolist())
    smallest, largest = COMMUNITY_SIZES
    chosen = [label for label, size in sizes.most_common() if smallest <= size <= largest]
    for label in chosen[:COMMUNITIES_SHOWN]:
        rows = (labels == label).nonzero()[0]
        members = sorted(rows.tolist(), key=lambda row: -engine.quality[row])
        titles = [engine.catalog[row].label for row in members]
        with st.expander(f"{titles[0]} and {len(titles) - 1} more"):
            st.write(", ".join(titles))


def _quality(engine: Engine) -> None:
    report = assess(engine.catalog)
    st.dataframe(
        [{"Field": item.field, "Present": item.share} for item in report.coverage],
        hide_index=True,
        column_config={"Present": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0)},
    )
    for finding in report.findings:
        text = f"**{finding.check}**: {finding.message}"
        if finding.examples:
            text += f" (e.g. {'; '.join(finding.examples)})"
        (st.info if finding.severity == 0 else st.warning)(text)
