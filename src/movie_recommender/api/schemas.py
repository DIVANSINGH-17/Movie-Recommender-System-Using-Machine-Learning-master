"""Request and response bodies.

These are separate from the domain models on purpose: renaming an internal field must not change
the public API without someone noticing.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from movie_recommender.models import (
    Collection,
    Movie,
    Rating,
    Recommendation,
    User,
    WatchlistEntry,
    validate_stars,
)
from movie_recommender.personal.profile import Affinity, TasteProfile
from movie_recommender.search.engine import Facets, Page
from movie_recommender.service.recommendation import GroupRecommendation, MoviePath
from movie_recommender.service.shelves import Shelf

Stars = Annotated[
    float, AfterValidator(validate_stars), Field(description="0.5 to 5 in half steps")
]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MovieSummary(Schema):
    id: int
    title: str
    year: int | None
    genres: list[str]
    rating: float
    votes: int

    @classmethod
    def of(cls, movie: Movie) -> MovieSummary:
        return cls(
            id=movie.movie_id,
            title=movie.title,
            year=movie.year,
            genres=list(movie.genres),
            rating=movie.vote_average,
            votes=movie.vote_count,
        )


class MovieDetail(MovieSummary):
    overview: str
    keywords: list[str]
    cast: list[str]
    directors: list[str]
    runtime: int | None
    language: str
    poster_url: str | None = None

    @classmethod
    def describe(cls, movie: Movie, poster_url: str | None) -> MovieDetail:
        return cls(
            **MovieSummary.of(movie).model_dump(),
            overview=movie.overview,
            keywords=list(movie.keywords),
            cast=list(movie.cast),
            directors=list(movie.directors),
            runtime=movie.runtime,
            language=movie.language,
            poster_url=poster_url,
        )


class MoviePage(Schema):
    items: list[MovieSummary]
    total: int
    offset: int
    limit: int
    has_more: bool

    @classmethod
    def of(cls, page: Page) -> MoviePage:
        return cls(
            items=[MovieSummary.of(movie) for movie in page.movies],
            total=page.total,
            offset=page.offset,
            limit=page.limit,
            has_more=page.has_more,
        )


class FacetCount(Schema):
    value: str
    count: int


class FacetsOut(Schema):
    genres: list[FacetCount]
    decades: list[FacetCount]
    languages: list[FacetCount]

    @classmethod
    def of(cls, facets: Facets) -> FacetsOut:
        def counts(pairs) -> list[FacetCount]:
            return [FacetCount(value=str(value), count=count) for value, count in pairs]

        return cls(
            genres=counts(facets.genres),
            decades=counts(facets.decades),
            languages=counts(facets.languages),
        )


class ReasonOut(Schema):
    kind: str
    text: str


class RecommendationOut(Schema):
    rank: int
    score: float
    movie: MovieSummary
    reasons: list[ReasonOut]

    @classmethod
    def of(cls, item: Recommendation) -> RecommendationOut:
        return cls(
            rank=item.rank,
            score=round(item.score, 6),
            movie=MovieSummary.of(item.movie),
            reasons=[ReasonOut(kind=r.kind.value, text=r.text) for r in item.reasons],
        )


class RecommendationList(Schema):
    """``build`` identifies the model, and should be sent back with feedback events."""

    build: str
    items: list[RecommendationOut]


class GroupIn(Schema):
    """Tokens of the other members, sent in the body because URLs end up in access logs."""

    member_tokens: list[str] = Field(min_length=1, max_length=9)


class GroupItem(RecommendationOut):
    member_scores: list[float]

    @classmethod
    def for_group(cls, item: GroupRecommendation) -> GroupItem:
        return cls(
            **RecommendationOut.of(item.recommendation).model_dump(),
            member_scores=[round(score, 4) for score in item.member_scores],
        )


class GroupList(Schema):
    build: str
    members: list[str]
    items: list[GroupItem]


class PathOut(Schema):
    movies: list[MovieSummary]
    similarities: list[float]

    @classmethod
    def of(cls, path: MoviePath) -> PathOut:
        return cls(
            movies=[MovieSummary.of(movie) for movie in path.movies],
            similarities=[round(value, 4) for value in path.similarities],
        )


class ShelfOut(Schema):
    key: str
    title: str
    items: list[RecommendationOut]

    @classmethod
    def of(cls, shelf: Shelf) -> ShelfOut:
        return cls(
            key=shelf.key,
            title=shelf.title,
            items=[RecommendationOut.of(item) for item in shelf.items],
        )


class UserIn(Schema):
    name: str = Field(min_length=1, max_length=60)


class UserOut(Schema):
    id: int
    name: str
    created_at: datetime

    @classmethod
    def of(cls, user: User) -> UserOut:
        return cls(id=user.user_id, name=user.name, created_at=user.created_at)


class NewUser(UserOut):
    """Returned once, on creation; the token cannot be retrieved later."""

    token: str
    token_expires_at: datetime


class RatingIn(Schema):
    stars: Stars


class RatingOut(Schema):
    movie_id: int
    stars: float
    rated_at: datetime

    @classmethod
    def of(cls, rating: Rating) -> RatingOut:
        return cls(movie_id=rating.movie_id, stars=rating.stars, rated_at=rating.rated_at)


class ImportOut(Schema):
    stored: int
    already_rated: int
    unmatched: list[str]


class WatchlistIn(Schema):
    note: str = Field(default="", max_length=500)


class WatchlistOut(Schema):
    movie_id: int
    added_at: datetime
    note: str

    @classmethod
    def of(cls, entry: WatchlistEntry) -> WatchlistOut:
        return cls(movie_id=entry.movie_id, added_at=entry.added_at, note=entry.note)


class CollectionIn(Schema):
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=1000)


class CollectionOrder(Schema):
    movie_ids: list[int] = Field(max_length=5000)


class CollectionOut(Schema):
    id: int
    name: str
    description: str
    movie_ids: list[int]

    @classmethod
    def of(cls, collection: Collection) -> CollectionOut:
        return cls(
            id=collection.collection_id,
            name=collection.name,
            description=collection.description,
            movie_ids=list(collection.movie_ids),
        )


class AffinityOut(Schema):
    name: str
    count: int
    average: float
    strength: float

    @classmethod
    def of(cls, item: Affinity) -> AffinityOut:
        return cls(
            name=item.name,
            count=item.count,
            average=round(item.average, 2),
            strength=round(item.strength, 3),
        )


class TasteOut(Schema):
    rating_count: int
    average: float
    minutes_watched: int
    histogram: dict[str, int]
    genres: list[AffinityOut]
    directors: list[AffinityOut]
    actors: list[AffinityOut]
    decades: list[AffinityOut]

    @classmethod
    def of(cls, profile: TasteProfile) -> TasteOut:
        return cls(
            rating_count=profile.rating_count,
            average=round(profile.average, 3),
            minutes_watched=profile.minutes_watched,
            histogram={f"{stars:g}": count for stars, count in profile.histogram},
            genres=[AffinityOut.of(item) for item in profile.genres],
            directors=[AffinityOut.of(item) for item in profile.directors],
            actors=[AffinityOut.of(item) for item in profile.actors],
            decades=[AffinityOut.of(item) for item in profile.decades],
        )


class EventIn(Schema):
    kind: str = Field(pattern="^(opened|saved|dismissed)$")
    movie_id: int
    build: str = Field(max_length=64)
    rank: int | None = Field(default=None, ge=1, le=1000)


class Health(Schema):
    status: str
    version: str
    build: str
    movies: int


class ErrorOut(Schema):
    """Every error response has this shape."""

    error: str
    message: str
    request_id: str
    suggestions: list[str] = []
    position: int | None = None
