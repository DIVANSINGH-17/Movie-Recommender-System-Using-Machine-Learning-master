"""Accounts and the signed-in user's own data."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Query, Response, UploadFile

from movie_recommender.api.dependencies import App, Credentials, CurrentUser
from movie_recommender.api.schemas import (
    CollectionIn,
    CollectionOrder,
    CollectionOut,
    ImportOut,
    MovieSummary,
    NewUser,
    RatingIn,
    RatingOut,
    TasteOut,
    UserIn,
    UserOut,
    WatchlistIn,
    WatchlistOut,
)
from movie_recommender.importers.base import MAX_EXPORT_BYTES
from movie_recommender.service.recommendation import Request

router = APIRouter(tags=["users"])

NO_CONTENT = 204


@router.post("/users", status_code=201)
def create_user(app: App, body: UserIn) -> NewUser:
    """Create an account and return its first token."""
    user = app.library.users.create(body.name)
    issued = app.library.tokens.issue(user.user_id, "created with account")
    return NewUser(
        **UserOut.of(user).model_dump(), token=issued.secret, token_expires_at=issued.expires_at
    )


@router.get("/me")
def me(user: CurrentUser) -> UserOut:
    return UserOut.of(user)


@router.delete("/me", status_code=NO_CONTENT)
def delete_me(app: App, user: CurrentUser) -> Response:
    """Delete the account with its ratings, lists, history and tokens."""
    app.library.users.delete(user.user_id)
    return Response(status_code=NO_CONTENT)


@router.post("/me/sign-out", status_code=NO_CONTENT)
def sign_out(app: App, user: CurrentUser, credentials: Credentials) -> Response:
    """Revoke the token used for this request."""
    if credentials is not None:
        app.library.tokens.revoke(credentials.credentials)
    return Response(status_code=NO_CONTENT)


@router.get("/me/taste")
def taste(app: App, user: CurrentUser) -> TasteOut:
    return TasteOut.of(app.recommendations.taste(user.user_id))


@router.get("/me/ratings")
def list_ratings(app: App, user: CurrentUser) -> list[RatingOut]:
    return [RatingOut.of(rating) for rating in app.library.ratings.of_user(user.user_id)]


@router.put("/me/ratings/{movie_id}")
def rate(app: App, user: CurrentUser, movie_id: int, body: RatingIn) -> RatingOut:
    """Rate a movie, replacing any earlier rating."""
    app.recommendations.require_movie(movie_id)
    return RatingOut.of(app.library.ratings.rate(user.user_id, movie_id, body.stars))


@router.delete("/me/ratings/{movie_id}", status_code=NO_CONTENT)
def unrate(app: App, user: CurrentUser, movie_id: int) -> Response:
    if not app.library.ratings.remove(user.user_id, movie_id):
        raise HTTPException(404, "you have not rated this movie")
    return Response(status_code=NO_CONTENT)


@router.post("/me/ratings/import")
def import_ratings(
    app: App,
    user: CurrentUser,
    file: Annotated[UploadFile, File(description="Letterboxd, IMDb or plain CSV export")],
    service: str | None = None,
    overwrite: bool = False,
) -> ImportOut:
    # Read one byte past the limit: enough to detect an oversized file without loading it all.
    content = file.file.read(MAX_EXPORT_BYTES + 1)
    if len(content) > MAX_EXPORT_BYTES:
        raise HTTPException(413, "the export is larger than 20 MB")
    titles = app.recommendations.engine.search.titles
    summary = app.library.import_ratings(user.user_id, content, titles, service, overwrite)
    return ImportOut(
        stored=summary.stored,
        already_rated=summary.already_rated,
        unmatched=[
            f"{rating.title} ({rating.year})" if rating.year else rating.title
            for rating in summary.result.unmatched
        ],
    )


@router.get("/me/ratings/export")
def export_ratings(app: App, user: CurrentUser) -> Response:
    content = app.library.export_ratings(user.user_id, app.recommendations.engine.catalog)
    return _csv(content, "ratings.csv")


@router.get("/me/watchlist")
def list_watchlist(app: App, user: CurrentUser) -> list[WatchlistOut]:
    return [WatchlistOut.of(entry) for entry in app.library.watchlist.of_user(user.user_id)]


@router.get("/me/watchlist/export")
def export_watchlist(app: App, user: CurrentUser) -> Response:
    content = app.library.export_watchlist(user.user_id, app.recommendations.engine.catalog)
    return _csv(content, "watchlist.csv")


@router.put("/me/watchlist/{movie_id}")
def add_to_watchlist(app: App, user: CurrentUser, movie_id: int, body: WatchlistIn) -> WatchlistOut:
    app.recommendations.require_movie(movie_id)
    return WatchlistOut.of(app.library.watchlist.add(user.user_id, movie_id, body.note))


@router.delete("/me/watchlist/{movie_id}", status_code=NO_CONTENT)
def remove_from_watchlist(app: App, user: CurrentUser, movie_id: int) -> Response:
    if not app.library.watchlist.remove(user.user_id, movie_id):
        raise HTTPException(404, "this movie is not on your watchlist")
    return Response(status_code=NO_CONTENT)


@router.put("/me/dismissals/{movie_id}", status_code=NO_CONTENT)
def dismiss(app: App, user: CurrentUser, movie_id: int) -> Response:
    """Never recommend this movie again."""
    app.recommendations.require_movie(movie_id)
    app.library.dismissals.dismiss(user.user_id, movie_id)
    return Response(status_code=NO_CONTENT)


@router.delete("/me/dismissals/{movie_id}", status_code=NO_CONTENT)
def undo_dismissal(app: App, user: CurrentUser, movie_id: int) -> Response:
    if not app.library.dismissals.restore(user.user_id, movie_id):
        raise HTTPException(404, "this movie was not dismissed")
    return Response(status_code=NO_CONTENT)


@router.get("/me/collections")
def list_collections(app: App, user: CurrentUser) -> list[CollectionOut]:
    return [CollectionOut.of(item) for item in app.library.collections.of_user(user.user_id)]


@router.post("/me/collections", status_code=201)
def create_collection(app: App, user: CurrentUser, body: CollectionIn) -> CollectionOut:
    created = app.library.collections.create(user.user_id, body.name, body.description)
    return CollectionOut.of(created)


@router.patch("/me/collections/{collection_id}")
def rename_collection(
    app: App, user: CurrentUser, collection_id: int, body: CollectionIn
) -> CollectionOut:
    renamed = app.library.collections.rename(
        user.user_id, collection_id, body.name, body.description
    )
    return CollectionOut.of(renamed)


@router.delete("/me/collections/{collection_id}", status_code=NO_CONTENT)
def delete_collection(app: App, user: CurrentUser, collection_id: int) -> Response:
    app.library.collections.delete(user.user_id, collection_id)
    return Response(status_code=NO_CONTENT)


@router.put("/me/collections/{collection_id}/movies/{movie_id}")
def add_to_collection(
    app: App, user: CurrentUser, collection_id: int, movie_id: int
) -> CollectionOut:
    app.recommendations.require_movie(movie_id)
    changed = app.library.collections.add_movie(user.user_id, collection_id, movie_id)
    return CollectionOut.of(changed)


@router.delete("/me/collections/{collection_id}/movies/{movie_id}")
def remove_from_collection(
    app: App, user: CurrentUser, collection_id: int, movie_id: int
) -> CollectionOut:
    changed = app.library.collections.remove_movie(user.user_id, collection_id, movie_id)
    return CollectionOut.of(changed)


@router.put("/me/collections/{collection_id}/order")
def reorder_collection(
    app: App, user: CurrentUser, collection_id: int, body: CollectionOrder
) -> CollectionOut:
    changed = app.library.collections.reorder(user.user_id, collection_id, body.movie_ids)
    return CollectionOut.of(changed)


@router.get("/me/collections/{collection_id}/suggestions")
def suggest_for_collection(
    app: App,
    user: CurrentUser,
    collection_id: int,
    count: Annotated[int, Query(ge=1, le=50)] = 10,
) -> list[MovieSummary]:
    """Movies that would fit a collection, judged by everything already in it."""
    collection = app.library.collections.get(user.user_id, collection_id)
    members = [m.movie_id for m in app.recommendations.movies(collection.movie_ids)]
    if not members:
        return []
    items = app.recommendations.similar_to(members, Request(count=count))
    return [MovieSummary.of(item.movie) for item in items]


def _csv(content: str, filename: str) -> Response:
    return Response(
        content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
