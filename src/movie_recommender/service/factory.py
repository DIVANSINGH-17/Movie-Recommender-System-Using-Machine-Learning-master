"""Wiring the application together."""

from __future__ import annotations

from dataclasses import dataclass
from types import TracebackType
from typing import Self

from movie_recommender.config import Settings
from movie_recommender.service.library import Library
from movie_recommender.service.recommendation import RecommendationService
from movie_recommender.storage.artifacts import ArtifactStore
from movie_recommender.storage.database import Database
from movie_recommender.tmdb.artwork import ArtworkService
from movie_recommender.tmdb.cache import ResponseCache
from movie_recommender.tmdb.client import TMDBClient


@dataclass(frozen=True, slots=True)
class Application:
    """The long-lived objects behind every interface; close it (or use ``with``) when done."""

    settings: Settings
    library: Library
    recommendations: RecommendationService
    artwork: ArtworkService

    def close(self) -> None:
        self.artwork.close()
        self.library.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def create_application(settings: Settings) -> Application:
    library = Library(Database(settings.paths.database))
    try:
        recommendations = RecommendationService(
            settings, ArtifactStore(settings.paths.model_dir), library
        )
    except Exception:
        library.close()
        raise
    return Application(settings, library, recommendations, create_artwork(settings))


def create_artwork(settings: Settings) -> ArtworkService:
    """Poster lookups, or placeholders only when no TMDB key is configured."""
    client = None
    if settings.tmdb.enabled:
        cache = ResponseCache(
            settings.paths.cache_dir / "tmdb.sqlite", settings.tmdb.cache_ttl_hours * 3600
        )
        client = TMDBClient(settings.tmdb, cache)
    return ArtworkService(client, settings.tmdb.image_base_url)
