"""Browsing and searching the catalogue."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query

from movie_recommender.analytics.people import describe_person
from movie_recommender.api.dependencies import App
from movie_recommender.api.schemas import (
    FacetsOut,
    MovieDetail,
    MoviePage,
    MovieSummary,
    PathOut,
    RecommendationList,
    RecommendationOut,
)
from movie_recommender.exceptions import MovieNotFoundError
from movie_recommender.search.engine import SortOrder

router = APIRouter(prefix="/movies", tags=["movies"])


@router.get("")
def browse(
    app: App,
    q: Annotated[str, Query(max_length=500, description="e.g. genre:comedy year:>=2000")] = "",
    sort: SortOrder = SortOrder.BEST,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1)] = 20,
) -> MoviePage:
    """List movies matching a structured query."""
    size = min(limit, app.settings.api.max_page_size)
    return MoviePage.of(app.recommendations.engine.search.browse(q, sort, size, offset))


@router.get("/facets")
def facets(app: App, q: Annotated[str, Query(max_length=500)] = "") -> FacetsOut:
    """Count the matches of a query by genre, decade and language."""
    return FacetsOut.of(app.recommendations.engine.search.facets(q))


@router.get("/complete")
def complete(
    app: App,
    prefix: Annotated[str, Query(min_length=1, max_length=100)],
    limit: Annotated[int, Query(ge=1, le=20)] = 8,
) -> list[MovieSummary]:
    """Suggest titles while someone is typing."""
    found = app.recommendations.engine.search.titles.complete(prefix, limit)
    return [MovieSummary.of(movie) for movie in found]


@router.get("/by-title")
def by_title(
    app: App,
    title: Annotated[str, Query(min_length=1, max_length=200)],
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
) -> list[MovieSummary]:
    """Find titles that resemble the text, allowing for typos."""
    matches = app.recommendations.engine.search.by_title(title, limit)
    return [MovieSummary.of(match.movie) for match in matches]


@router.get("/by-plot")
def by_plot(
    app: App,
    description: Annotated[str, Query(min_length=3, max_length=2000)],
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
) -> list[MovieSummary]:
    """Find movies from a description of what happens in them."""
    matches = app.recommendations.engine.search.by_plot(description, limit)
    return [MovieSummary.of(movie) for movie, _ in matches]


@router.get("/between")
def between(
    app: App, first: int, second: int, count: Annotated[int, Query(ge=1, le=50)] = 5
) -> RecommendationList:
    """Movies that would suit a fan of either of two others."""
    items = app.recommendations.between(first, second, count)
    return RecommendationList(
        build=app.recommendations.engine.build_id,
        items=[RecommendationOut.of(item) for item in items],
    )


@router.get("/path")
def path(app: App, first: int, second: int) -> PathOut:
    """A chain of similar movies leading from one to another."""
    found = app.recommendations.path(first, second)
    if found is None:
        raise MovieNotFoundError(f"a path from {first} to {second}")
    return PathOut.of(found)


@router.get("/people/{name}")
def person(app: App, name: str) -> dict:
    """Someone's films in the catalogue."""
    summary = describe_person(app.recommendations.engine.catalog, name)
    if summary is None:
        raise MovieNotFoundError(f"films by {name}")
    return {
        "name": summary.name,
        "years_active": summary.years_active,
        "average_rating": round(summary.average_rating, 2),
        "directed": [MovieSummary.of(movie) for movie in summary.directed],
        "acted_in": [MovieSummary.of(movie) for movie in summary.acted_in],
        "genres": dict(summary.genres),
        "collaborators": dict(summary.collaborators),
    }


@router.get("/{movie_id}")
def detail(app: App, movie_id: int) -> MovieDetail:
    movie = app.recommendations.movie(movie_id)
    # Without a TMDB key the artwork service produces data URIs, which do not belong in an API.
    poster = app.artwork.poster_url(movie, 500)
    return MovieDetail.describe(movie, poster if poster.startswith("http") else None)
