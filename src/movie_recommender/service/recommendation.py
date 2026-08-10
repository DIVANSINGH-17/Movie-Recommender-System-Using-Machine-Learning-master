"""Recommendation use cases."""

from __future__ import annotations

import enum
import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from movie_recommender.config import Settings
from movie_recommender.exceptions import MovieNotFoundError
from movie_recommender.models import Movie, Recommendation
from movie_recommender.personal.group import GroupStrategy, combine_members
from movie_recommender.personal.onboarding import needs_onboarding
from movie_recommender.personal.profile import TasteProfile, seeds_from_ratings, summarise
from movie_recommender.pipeline import load_bundle
from movie_recommender.ranking.filters import MovieFilter
from movie_recommender.recommenders.base import Seeds
from movie_recommender.service.engine import Engine
from movie_recommender.service.library import Library
from movie_recommender.similarity.paths import bridge
from movie_recommender.storage.artifacts import ArtifactStore

logger = logging.getLogger(__name__)


class Mode(enum.StrEnum):
    """Which models to use for a request."""

    HYBRID = "hybrid"
    CONTENT = "content"
    COLLABORATIVE = "collaborative"


@dataclass(frozen=True, slots=True)
class Request:
    """Options common to every kind of recommendation."""

    count: int = 10
    movie_filter: MovieFilter = field(default_factory=MovieFilter)
    diversity: float | None = None
    mode: Mode = Mode.HYBRID

    def __post_init__(self) -> None:
        if self.count < 1:
            raise ValueError("count must be at least 1")
        if self.diversity is not None and not 0 <= self.diversity <= 1:
            raise ValueError("diversity must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class GroupRecommendation:
    recommendation: Recommendation
    member_scores: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class MoviePath:
    movies: tuple[Movie, ...]
    similarities: tuple[float, ...]


class RecommendationService:
    """Answers recommendation requests from the current model build.

    Safe to share between threads: the engine is replaced by a single reference assignment, and
    each method reads that reference once so it never mixes two builds.
    """

    def __init__(self, settings: Settings, store: ArtifactStore, library: Library) -> None:
        self.settings = settings
        self.library = library
        self._store = store
        self._reload_lock = threading.Lock()
        self._engine = Engine(load_bundle(store), settings)

    @property
    def engine(self) -> Engine:
        return self._engine

    def reload_if_changed(self) -> bool:
        """Switch to the current build if it is not the one in use."""
        with self._reload_lock:
            current = self._store.current_id()
            if current is None or current == self._engine.build_id:
                return False
            self._engine = Engine(load_bundle(self._store), self.settings)
        logger.info("switched model", extra={"build": current})
        return True

    def similar_to(
        self, movies: Sequence[int | str], request: Request | None = None
    ) -> list[Recommendation]:
        """Movies like all of the given ones. Each is an id or a title."""
        engine, request = self._engine, request or Request()
        if not movies:
            raise ValueError("name at least one movie")
        found = [engine.search.titles.resolve(movie) for movie in movies]
        positions = [engine.catalog.position(movie.movie_id) for movie in found]
        return self._recommend(engine, Seeds.of(*dict.fromkeys(positions)), request)

    def for_user(self, user_id: int, request: Request | None = None) -> list[Recommendation]:
        """Personal recommendations, or well-regarded recent films for an empty history."""
        engine, request = self._engine, request or Request()
        ratings = self.library.ratings.of_user(user_id)
        if not ratings:
            self.library.users.get(user_id)
        seeds = seeds_from_ratings(ratings, engine.catalog)
        hidden = self._hidden_rows(engine, user_id)
        if not seeds.liked:
            # Knowing only dislikes says what to avoid but not where to look.
            return engine.select(
                engine.trending,
                request.count,
                movie_filter=request.movie_filter,
                exclude=hidden,
                diversity=request.diversity,
            )
        return self._recommend(engine, seeds, request, hidden)

    def popular(self, request: Request | None = None) -> list[Recommendation]:
        """Best-regarded films, without personalisation."""
        engine, request = self._engine, request or Request()
        return engine.select(
            engine.quality,
            request.count,
            movie_filter=request.movie_filter,
            diversity=request.diversity or 0.0,
        )

    def for_group(
        self,
        user_ids: Sequence[int],
        request: Request | None = None,
        strategy: GroupStrategy = GroupStrategy.FAIR,
    ) -> list[GroupRecommendation]:
        """Films for several users at once, leaving out anything one of them has rated."""
        engine, request = self._engine, request or Request()
        members = list(dict.fromkeys(user_ids))
        if not members:
            raise ValueError("a group needs at least one member")
        member_scores, seeds, hidden = [], [], []
        for user_id in members:
            self.library.users.get(user_id)
            own = seeds_from_ratings(self.library.ratings.of_user(user_id), engine.catalog)
            seeds.append(own)
            hidden.append(self._hidden_rows(engine, user_id))
            scores, _ = self._score(engine, own, request.mode)
            member_scores.append(scores)

        combined = combine_members(member_scores, strategy)
        everyone = Seeds(
            np.concatenate([own.positions for own in seeds]),
            np.concatenate([own.weights for own in seeds]),
        )
        chosen = engine.select(
            combined.combined,
            request.count,
            seeds=everyone,
            movie_filter=request.movie_filter,
            exclude=np.unique(np.concatenate(hidden)),
            diversity=request.diversity,
        )
        return [
            GroupRecommendation(
                item, combined.member_scores(engine.catalog.position(item.movie.movie_id))
            )
            for item in chosen
        ]

    def between(self, first: int | str, second: int | str, count: int = 5) -> list[Recommendation]:
        """Films that would suit a fan of either of two movies."""
        engine = self._engine
        rows = [
            engine.catalog.position(engine.search.titles.resolve(movie).movie_id)
            for movie in (first, second)
        ]
        scores = [engine.bundle.content.score(Seeds.of(row)) for row in rows]
        chosen = bridge(scores[0], scores[1], count, np.array(rows))
        seeds = Seeds.of(*rows)
        return [
            Recommendation(
                engine.catalog[int(row)],
                float(np.sqrt(scores[0][row] * scores[1][row])),
                rank,
                engine.explainer.explain(int(row), seeds),
            )
            for rank, row in enumerate(chosen, start=1)
        ]

    def path(self, first: int | str, second: int | str) -> MoviePath | None:
        """A chain of similar films leading from one movie to another."""
        engine = self._engine
        start, end = (
            engine.catalog.position(engine.search.titles.resolve(movie).movie_id)
            for movie in (first, second)
        )
        found = engine.graph.path(start, end)
        if found is None:
            return None
        return MoviePath(tuple(engine.catalog[row] for row in found.rows), found.similarities)

    def movie(self, movie_id: int) -> Movie:
        return self._engine.catalog.get(movie_id)

    def movies(self, movie_ids: Sequence[int]) -> list[Movie]:
        """Look up several ids, silently skipping any the current catalogue lacks."""
        catalog = self._engine.catalog
        return [catalog.get(movie_id) for movie_id in movie_ids if movie_id in catalog]

    def onboarding(self, user_id: int, count: int = 12, seed: int | None = None) -> list[Movie]:
        """Films to ask a new user about."""
        rated = {rating.movie_id for rating in self.library.ratings.of_user(user_id)}
        skipped = self.library.dismissals.of_user(user_id)
        return self._engine.onboarding.questions(count, frozenset(rated) | skipped, seed)

    def needs_onboarding(self, user_id: int) -> bool:
        return needs_onboarding(len(self.library.ratings.of_user(user_id)))

    def taste(self, user_id: int) -> TasteProfile:
        self.library.users.get(user_id)
        return summarise(self.library.ratings.of_user(user_id), self._engine.catalog)

    def require_movie(self, movie_id: int) -> None:
        if movie_id not in self._engine.catalog:
            raise MovieNotFoundError(movie_id)

    def _recommend(
        self,
        engine: Engine,
        seeds: Seeds,
        request: Request,
        hidden: np.ndarray | None = None,
    ) -> list[Recommendation]:
        scores, components = self._score(engine, seeds, request.mode)
        exclude = seeds.positions if hidden is None else np.union1d(seeds.positions, hidden)
        return engine.select(
            scores,
            request.count,
            seeds=seeds,
            movie_filter=request.movie_filter,
            exclude=exclude,
            diversity=request.diversity,
            component_scores=components,
        )

    @staticmethod
    def _score(
        engine: Engine, seeds: Seeds, mode: Mode
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Score the catalogue, falling back to content when nothing collaborative applies."""
        hybrid = engine.hybrid
        if mode is Mode.CONTENT:
            return engine.bundle.content.score(seeds), {}
        components = hybrid.component_scores(seeds)
        if mode is Mode.COLLABORATIVE:
            names = {model.name for model in engine.bundle.collaborative}
            known = {name: s for name, s in components.items() if np.isfinite(s).any()}
            collaborative = {name: s for name, s in known.items() if name in names}
            if not collaborative:
                return engine.bundle.content.score(seeds), {}
            blank = np.full(len(engine.catalog), np.nan)
            only = {name: collaborative.get(name, blank) for name in components}
            return hybrid.combine(only), components
        return hybrid.combine(components), components

    def _hidden_rows(self, engine: Engine, user_id: int) -> np.ndarray:
        """Rows this user has already rated or dismissed."""
        ids = {rating.movie_id for rating in self.library.ratings.of_user(user_id)}
        ids |= self.library.dismissals.of_user(user_id)
        return np.array(
            [engine.catalog.position(i) for i in ids if i in engine.catalog], dtype=np.int64
        )
