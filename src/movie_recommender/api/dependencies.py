"""Values injected into request handlers."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Query, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from movie_recommender.api.errors import InvalidParameter
from movie_recommender.models import User
from movie_recommender.ranking.filters import MovieFilter
from movie_recommender.service.factory import Application
from movie_recommender.service.recommendation import Mode
from movie_recommender.service.recommendation import Request as RecommendationRequest

_bearer = HTTPBearer(auto_error=False, description="Token returned when the user was created")


def get_application(request: Request) -> Application:
    return request.app.state.application


App = Annotated[Application, Depends(get_application)]
Credentials = Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]


def get_optional_user(app: App, credentials: Credentials) -> User | None:
    """The signed-in user, or None without a token. A bad token is always an error."""
    if credentials is None:
        return None
    user_id = app.library.tokens.authenticate(credentials.credentials)
    if user_id is None:
        raise HTTPException(
            401, "the token is invalid or has expired", {"WWW-Authenticate": "Bearer"}
        )
    return app.library.users.get(user_id)


def get_user(user: Annotated[User | None, Depends(get_optional_user)]) -> User:
    if user is None:
        raise HTTPException(401, "a bearer token is required", {"WWW-Authenticate": "Bearer"})
    return user


CurrentUser = Annotated[User, Depends(get_user)]
OptionalUser = Annotated[User | None, Depends(get_optional_user)]


def get_filter(
    genre: Annotated[list[str], Query(description="Genres that must all be present")] = [],  # noqa: B006
    any_genre: Annotated[list[str], Query(description="At least one of these genres")] = [],  # noqa: B006
    exclude_genre: Annotated[list[str], Query()] = [],  # noqa: B006
    person: Annotated[list[str], Query(description="Director or cast member")] = [],  # noqa: B006
    language: Annotated[list[str], Query(description="Original language code")] = [],  # noqa: B006
    min_year: int | None = None,
    max_year: int | None = None,
    min_runtime: Annotated[int | None, Query(ge=0)] = None,
    max_runtime: Annotated[int | None, Query(ge=0)] = None,
    min_rating: Annotated[float | None, Query(ge=0, le=10)] = None,
    min_votes: Annotated[int | None, Query(ge=0)] = None,
) -> MovieFilter:
    try:
        return MovieFilter(
            genres=tuple(genre),
            any_genres=tuple(any_genre),
            exclude_genres=tuple(exclude_genre),
            people=tuple(person),
            languages=tuple(language),
            min_year=min_year,
            max_year=max_year,
            min_runtime=min_runtime,
            max_runtime=max_runtime,
            min_rating=min_rating,
            min_votes=min_votes,
        )
    except ValueError as error:
        raise InvalidParameter(str(error)) from error


def get_recommendation_request(
    app: App,
    movie_filter: Annotated[MovieFilter, Depends(get_filter)],
    count: Annotated[int, Query(ge=1)] = 10,
    diversity: Annotated[float | None, Query(ge=0, le=1)] = None,
    mode: Mode = Mode.HYBRID,
) -> RecommendationRequest:
    return RecommendationRequest(
        count=min(count, app.settings.api.max_page_size),
        movie_filter=movie_filter,
        diversity=diversity,
        mode=mode,
    )


Options = Annotated[RecommendationRequest, Depends(get_recommendation_request)]
