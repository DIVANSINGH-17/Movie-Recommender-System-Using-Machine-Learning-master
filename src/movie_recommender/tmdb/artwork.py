"""Poster lookup that never blocks or breaks a page."""

from __future__ import annotations

import html
import logging
import textwrap
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from urllib.parse import quote

from movie_recommender.exceptions import TMDBAuthError, TMDBError
from movie_recommender.models import Movie
from movie_recommender.tmdb.client import MovieDetails, TMDBClient

logger = logging.getLogger(__name__)

POSTER_WIDTHS = (92, 154, 185, 342, 500, 780)
_PALETTE = ("#3d5a80", "#6d597a", "#355070", "#2a6f6b", "#7a4b3a", "#4a5759", "#5b5f97")


class ArtworkService:
    """Resolves posters for a page of movies in parallel.

    The original page fetched five posters one after another on every click and stopped rendering
    when one failed. Here lookups share a deadline, and anything missing gets a generated
    placeholder. After repeated failures lookups pause for a while, so an outage at TMDB does
    not add a timeout to every page.
    """

    FAILURE_LIMIT = 5
    PAUSE_SECONDS = 60.0

    def __init__(
        self,
        client: TMDBClient | None,
        image_base_url: str,
        workers: int = 8,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self._image_base_url = image_base_url.rstrip("/")
        self._executor = ThreadPoolExecutor(workers, "artwork") if client else None
        self._clock = clock
        self._failures = 0
        self._paused_until = 0.0

    @property
    def available(self) -> bool:
        return self._client is not None and self._clock() >= self._paused_until

    def poster_url(self, movie: Movie, width: int = 342) -> str:
        return self.poster_urls([movie], width)[0]

    def poster_urls(
        self, movies: Sequence[Movie], width: int = 342, deadline: float = 4.0
    ) -> list[str]:
        """One URL per movie, in order. Slow or failed lookups yield placeholders."""
        size = next((w for w in POSTER_WIDTHS if w >= width), POSTER_WIDTHS[-1])
        if not self.available or self._executor is None:
            return [placeholder(movie) for movie in movies]
        futures = [self._executor.submit(self.details, movie.movie_id) for movie in movies]
        ends_at = self._clock() + deadline
        urls = []
        for movie, future in zip(movies, futures, strict=True):
            try:
                details = future.result(timeout=max(0.0, ends_at - self._clock()))
            except FutureTimeout:
                future.cancel()
                details = None
            if details is not None and details.poster_path:
                urls.append(f"{self._image_base_url}/w{size}{details.poster_path}")
            else:
                urls.append(placeholder(movie))
        return urls

    def details(self, movie_id: int) -> MovieDetails | None:
        """TMDB details, or None if they cannot be had right now."""
        if not self.available or self._client is None:
            return None
        try:
            details = self._client.movie(movie_id)
        except TMDBAuthError as error:
            # Retrying cannot fix a rejected key, so stop asking until restart.
            logger.error("artwork disabled", extra={"error": error})
            self._paused_until = float("inf")
            return None
        except TMDBError as error:
            if error.status != 404:
                self._note_failure(error)
            return None
        self._failures = 0
        return details

    def _note_failure(self, error: TMDBError) -> None:
        self._failures += 1
        logger.warning("artwork lookup failed", extra={"error": error, "failures": self._failures})
        if self._failures >= self.FAILURE_LIMIT:
            self._paused_until = self._clock() + self.PAUSE_SECONDS
            self._failures = 0

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
        if self._client is not None:
            self._client.close()


def placeholder(movie: Movie) -> str:
    """An SVG data URI showing the title, so a missing poster still identifies the film."""
    colour = _PALETTE[movie.movie_id % len(_PALETTE)]
    lines = textwrap.wrap(movie.title, width=16)[:5] or [""]
    top = 270 - 22 * (len(lines) - 1)
    text = "".join(
        f'<text x="180" y="{top + 44 * index}">{html.escape(line)}</text>'
        for index, line in enumerate(lines)
    )
    year = f'<text x="180" y="480" font-size="24" opacity=".7">{movie.year}</text>' if movie.year else ""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 540" width="360" height="540">'
        f'<rect width="360" height="540" fill="{colour}"/>'
        '<g fill="#fff" font-family="sans-serif" font-size="34" text-anchor="middle">'
        f"{text}{year}</g></svg>"
    )
    return "data:image/svg+xml;utf8," + quote(svg)
