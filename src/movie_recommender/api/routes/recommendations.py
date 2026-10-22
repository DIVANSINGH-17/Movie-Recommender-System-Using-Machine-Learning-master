"""Recommendation endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Response

from movie_recommender.api.dependencies import App, CurrentUser, OptionalUser, Options
from movie_recommender.api.schemas import (
    EventIn,
    GroupIn,
    GroupItem,
    GroupList,
    MovieSummary,
    RecommendationList,
    RecommendationOut,
    ShelfOut,
)
from movie_recommender.models import Recommendation
from movie_recommender.personal.group import GroupStrategy
from movie_recommender.service.factory import Application
from movie_recommender.service.shelves import HomePage
from movie_recommender.storage.events import EventKind

router = APIRouter(tags=["recommendations"])


def _as_list(
    app: Application, items: list[Recommendation], user_id: int | None
) -> RecommendationList:
    """Build the response and record what was shown, so feedback has a denominator."""
    build = app.recommendations.engine.build_id
    app.library.events.record_shown(user_id, [item.movie.movie_id for item in items], build)
    return RecommendationList(build=build, items=[RecommendationOut.of(item) for item in items])


@router.get("/recommendations")
def for_me(app: App, user: CurrentUser, options: Options) -> RecommendationList:
    """Personal recommendations for the signed-in user."""
    return _as_list(app, app.recommendations.for_user(user.user_id, options), user.user_id)


@router.get("/recommendations/similar")
def similar(
    app: App,
    user: OptionalUser,
    options: Options,
    movie_id: Annotated[list[int], Query(min_length=1, max_length=20)],
) -> RecommendationList:
    """Movies like all of the given ones."""
    items = app.recommendations.similar_to(movie_id, options)
    return _as_list(app, items, user.user_id if user else None)


@router.get("/recommendations/popular")
def popular(app: App, user: OptionalUser, options: Options) -> RecommendationList:
    """The best-regarded movies, without personalisation."""
    return _as_list(app, app.recommendations.popular(options), user.user_id if user else None)


@router.post("/recommendations/group")
def group(
    app: App,
    user: CurrentUser,
    options: Options,
    others: GroupIn,
    strategy: GroupStrategy = GroupStrategy.FAIR,
) -> GroupList:
    """Movies for the signed-in user together with others.

    Every other member is identified by their own token, because the scores returned reveal
    something about each person's ratings.
    """
    members = [user]
    for token in others.member_tokens:
        user_id = app.library.tokens.authenticate(token)
        if user_id is None:
            raise HTTPException(422, "a member token is invalid or has expired")
        if all(member.user_id != user_id for member in members):
            members.append(app.library.users.get(user_id))
    items = app.recommendations.for_group([m.user_id for m in members], options, strategy)
    return GroupList(
        build=app.recommendations.engine.build_id,
        members=[member.name for member in members],
        items=[GroupItem.for_group(item) for item in items],
    )


@router.get("/home")
def home(
    app: App, user: OptionalUser, size: Annotated[int, Query(ge=4, le=30)] = 12
) -> list[ShelfOut]:
    """Themed rows for a landing page."""
    shelves = HomePage(app.recommendations).build(user.user_id if user else None, size)
    return [ShelfOut.of(shelf) for shelf in shelves]


@router.get("/onboarding")
def onboarding(
    app: App,
    user: CurrentUser,
    count: Annotated[int, Query(ge=1, le=50)] = 12,
    seed: int | None = None,
) -> list[MovieSummary]:
    """Movies worth asking a new user to rate."""
    movies = app.recommendations.onboarding(user.user_id, count, seed)
    return [MovieSummary.of(movie) for movie in movies]


@router.post("/events", status_code=204)
def record_event(app: App, user: OptionalUser, event: EventIn) -> Response:
    """Report that a recommendation was opened, saved or dismissed."""
    app.recommendations.require_movie(event.movie_id)
    app.library.events.record(
        EventKind(event.kind),
        event.movie_id,
        event.build,
        user.user_id if user else None,
        event.rank,
    )
    return Response(status_code=204)
