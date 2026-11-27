"""Charts, drawn with one palette in light and dark themes."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from movie_recommender.personal.profile import Affinity

_LIGHT = {"series": "#257de0", "low": "#ec4647", "neutral": "#efefef", "muted": "#666666"}
_DARK = {"series": "#338ced", "low": "#eb6263", "neutral": "#383838", "muted": "#9c9c9c"}


def _palette() -> dict[str, str]:
    return _DARK if st.get_option("theme.base") == "dark" else _LIGHT


def _show(chart: alt.Chart, table: pd.DataFrame) -> None:
    """Draw a chart followed by its numbers, for anyone who cannot read them off the marks."""
    st.altair_chart(chart, use_container_width=True)
    with st.expander("Show as table"):
        st.dataframe(table, hide_index=True)


def rating_histogram(histogram: tuple[tuple[float, int], ...]) -> None:
    frame = pd.DataFrame(histogram, columns=["stars", "films"])
    chart = (
        alt.Chart(frame)
        .mark_bar(color=_palette()["series"], cornerRadiusEnd=4)
        .encode(
            x=alt.X("stars:O", title="Stars", axis=alt.Axis(labelAngle=0, format="g")),
            y=alt.Y("films:Q", title="Films", axis=alt.Axis(tickMinStep=1)),
            tooltip=[alt.Tooltip("stars:Q", title="Stars"), alt.Tooltip("films:Q", title="Films")],
        )
        .properties(height=240)
    )
    _show(chart, frame)


def affinity_bars(items: tuple[Affinity, ...], subject: str) -> None:
    """How far each genre or person sits above or below the viewer's own average.

    Direction is shown by the side of the zero line as well as by colour.
    """
    frame = pd.DataFrame(
        [(item.name, item.strength, item.average, item.count) for item in items],
        columns=[subject, "difference", "average", "films"],
    )
    colours = _palette()
    bars = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=4, height={"band": 0.7})
        .encode(
            y=alt.Y(f"{subject}:N", sort=None, title=None),
            x=alt.X("difference:Q", title="Stars above or below your average"),
            color=alt.condition(
                alt.datum.difference >= 0,
                alt.value(colours["series"]),
                alt.value(colours["low"]),
            ),
            tooltip=[
                alt.Tooltip(f"{subject}:N", title=subject.capitalize()),
                alt.Tooltip("difference:Q", title="Difference", format="+.2f"),
                alt.Tooltip("average:Q", title="Your average", format=".2f"),
                alt.Tooltip("films:Q", title="Films"),
            ],
        )
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=colours["muted"]).encode(x="x:Q")
    _show((bars + zero).properties(height=max(120, 30 * len(frame))), frame)


def releases(counts: pd.Series) -> None:
    frame = counts.rename_axis("year").reset_index()
    colour = _palette()["series"]
    hover = alt.selection_point(on="pointerover", nearest=True, fields=["year"], empty=False)
    base = alt.Chart(frame).encode(
        x=alt.X("year:Q", title=None, axis=alt.Axis(format="d")),
        y=alt.Y("movies:Q", title="Films"),
    )
    line = base.mark_line(color=colour, strokeWidth=2)
    points = (
        base.mark_circle(color=colour, size=80)
        .encode(
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=[
                alt.Tooltip("year:Q", title="Year", format="d"),
                alt.Tooltip("movies:Q", title="Films"),
            ],
        )
        .add_params(hover)
    )
    _show((line + points).properties(height=260), frame)


def genre_trends(shares: pd.DataFrame, limit: int = 9) -> None:
    """Small multiples: nine overlapping lines in nine colours could not be told apart."""
    frame = (
        shares.iloc[:, :limit]
        .rename_axis(index="decade", columns="genre")
        .stack()
        .rename("share")
        .reset_index()
    )
    chart = (
        alt.Chart(frame)
        .mark_line(color=_palette()["series"], strokeWidth=2, point=alt.OverlayMarkDef(size=50))
        .encode(
            x=alt.X("decade:O", title=None, axis=alt.Axis(labelAngle=0, labelOverlap=True)),
            y=alt.Y("share:Q", title=None, axis=alt.Axis(format="%", tickCount=3)),
            tooltip=[
                alt.Tooltip("genre:N", title="Genre"),
                alt.Tooltip("decade:O", title="Decade"),
                alt.Tooltip("share:Q", title="Share of films", format=".1%"),
            ],
        )
        .properties(width=200, height=110)
        .facet(facet=alt.Facet("genre:N", title=None, sort=list(shares.columns[:limit])), columns=3)
    )
    _show(chart, frame)


def genre_pairs(lift: pd.DataFrame) -> None:
    """Heat map of lift on a log scale, so "half as often" and "twice as often" look equal."""
    frame = (
        lift.rename_axis(index="first", columns="second")
        .stack()
        .rename("lift")
        .reset_index()
        .dropna()
    )
    frame["strength"] = np.log2(frame["lift"].clip(lower=0.25, upper=4))
    colours = _palette()
    chart = (
        alt.Chart(frame)
        .mark_rect(stroke="transparent", strokeWidth=2)
        .encode(
            x=alt.X("first:N", title=None, axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("second:N", title=None),
            color=alt.Color(
                "strength:Q",
                title="Together vs. chance",
                scale=alt.Scale(
                    domain=[-2, 0, 2],
                    range=[colours["low"], colours["neutral"], colours["series"]],
                ),
                legend=alt.Legend(
                    values=[-2, -1, 0, 1, 2],
                    labelExpr="{'-2':'¼×','-1':'½×','0':'same','1':'2×','2':'4×'}[datum.value]",
                ),
            ),
            tooltip=[
                alt.Tooltip("first:N", title="Genre"),
                alt.Tooltip("second:N", title="With"),
                alt.Tooltip("lift:Q", title="Times as often as chance", format=".2f"),
            ],
        )
        .properties(height=460)
    )
    _show(chart, frame[["first", "second", "lift"]])


def rating_by_runtime(grouped: pd.DataFrame) -> None:
    frame = grouped.reset_index()
    chart = (
        alt.Chart(frame)
        .mark_line(color=_palette()["series"], strokeWidth=2, point=alt.OverlayMarkDef(size=60))
        .encode(
            x=alt.X("runtime:Q", title="Runtime in minutes", scale=alt.Scale(zero=False)),
            y=alt.Y("mean:Q", title="Average rating", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("runtime:Q", title="Minutes from"),
                alt.Tooltip("mean:Q", title="Average rating", format=".2f"),
                alt.Tooltip("count:Q", title="Films"),
            ],
        )
        .properties(height=260)
    )
    _show(chart, frame)
