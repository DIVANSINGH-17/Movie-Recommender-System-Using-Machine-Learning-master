"""HTTP access to TMDB with retries, pacing and caching."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import requests

from movie_recommender import __version__
from movie_recommender.config import TMDBSettings
from movie_recommender.data import parsing
from movie_recommender.exceptions import TMDBAuthError, TMDBError, TMDBNotFoundError
from movie_recommender.tmdb.cache import ResponseCache
from movie_recommender.tmdb.ratelimit import TokenBucket

logger = logging.getLogger(__name__)

RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_BACKOFF_SECONDS = 10.0


@dataclass(frozen=True, slots=True)
class MovieDetails:
    """The parts of a TMDB movie response that the static dataset lacks."""

    movie_id: int
    poster_path: str | None
    backdrop_path: str | None
    tagline: str
    overview: str
    homepage: str
    imdb_id: str | None
    trailer_url: str | None

    @classmethod
    def from_response(cls, data: Mapping[str, Any]) -> MovieDetails:
        return cls(
            movie_id=int(data["id"]),
            poster_path=data.get("poster_path") or None,
            backdrop_path=data.get("backdrop_path") or None,
            tagline=parsing.parse_text(data.get("tagline")),
            overview=parsing.parse_text(data.get("overview")),
            homepage=parsing.parse_text(data.get("homepage")),
            imdb_id=data.get("imdb_id") or None,
            trailer_url=_trailer_url(data.get("videos")),
        )


@dataclass(frozen=True, slots=True)
class WatchProvider:
    name: str
    kind: str
    logo_path: str | None


class TMDBClient:
    """Fetches from TMDB, using the cache first.

    A v3 key is sent as a query parameter because that is the only place TMDB accepts it, so
    error messages name the endpoint and never include the full URL.
    """

    def __init__(
        self,
        settings: TMDBSettings,
        cache: ResponseCache | None = None,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not settings.enabled:
            raise TMDBAuthError("no TMDB API key is configured; set TMDB_API_KEY")
        self._settings = settings
        self._cache = cache
        self._session = session or requests.Session()
        self._session.headers["User-Agent"] = f"movie-recommender/{__version__}"
        self._bucket = TokenBucket(settings.requests_per_second)
        self._sleep = sleep

    def movie(self, movie_id: int) -> MovieDetails:
        data = self.get(f"movie/{int(movie_id)}", append_to_response="videos")
        return MovieDetails.from_response(data)

    def watch_providers(self, movie_id: int, region: str) -> list[WatchProvider]:
        """Where a movie can be streamed, rented or bought in a region (ISO 3166-1 code)."""
        data = self.get(f"movie/{int(movie_id)}/watch/providers")
        offers = (data.get("results") or {}).get(region.upper()) or {}
        providers = []
        seen: set[tuple[str, str]] = set()
        for source, kind in (("flatrate", "stream"), ("rent", "rent"), ("buy", "buy")):
            for offer in offers.get(source) or ():
                name = str(offer.get("provider_name", ""))
                if name and (name, kind) not in seen:
                    seen.add((name, kind))
                    providers.append(WatchProvider(name, kind, offer.get("logo_path")))
        return providers

    def get(self, endpoint: str, **parameters: str) -> dict[str, Any]:
        """GET an endpoint, falling back to an expired cached response if TMDB is unavailable."""
        parameters.setdefault("language", self._settings.language)
        key = endpoint + "?" + "&".join(f"{k}={v}" for k, v in sorted(parameters.items()))
        cached = self._cache.get(key) if self._cache else None
        if cached is not None and cached.fresh:
            return cached.value
        try:
            data = self._request(endpoint, parameters)
        except (TMDBAuthError, TMDBNotFoundError):
            raise
        except TMDBError as error:
            if cached is None:
                raise
            logger.warning("serving stale TMDB data", extra={"endpoint": endpoint, "error": error})
            return cached.value
        if self._cache:
            self._cache.put(key, data)
        return data

    def _request(self, endpoint: str, parameters: Mapping[str, str]) -> dict[str, Any]:
        url = f"{self._settings.base_url.rstrip('/')}/{endpoint}"
        attempts = self._settings.max_retries + 1
        failure = TMDBError(f"no request was made for {endpoint}")
        for attempt in range(attempts):
            self._bucket.acquire()
            retry_after: float | None = None
            try:
                response = self._session.get(
                    url,
                    params={**parameters, "api_key": self._settings.api_key},
                    timeout=self._settings.timeout_seconds,
                )
            except (requests.ConnectionError, requests.Timeout) as error:
                # The exception text contains the URL, and with it the key.
                failure = TMDBError(f"{type(error).__name__} while requesting {endpoint}")
            except requests.RequestException as error:
                raise TMDBError(f"{type(error).__name__} while requesting {endpoint}") from None
            else:
                if response.ok:
                    return self._decode(response, endpoint)
                failure = _error_for(response, endpoint)
                if response.status_code not in RETRYABLE_STATUSES:
                    raise failure
                retry_after = parsing.parse_float(response.headers.get("Retry-After"), None)
            if attempt + 1 < attempts:
                self._sleep(_backoff(attempt, retry_after))
        raise failure

    @staticmethod
    def _decode(response: requests.Response, endpoint: str) -> dict[str, Any]:
        try:
            data = response.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise TMDBError(f"{endpoint} did not return a JSON object", response.status_code)
        return data

    def close(self) -> None:
        self._session.close()
        if self._cache:
            self._cache.close()


def _error_for(response: requests.Response, endpoint: str) -> TMDBError:
    status = response.status_code
    if status in (401, 403):
        return TMDBAuthError("TMDB rejected the API key", status)
    if status == 404:
        return TMDBNotFoundError(f"TMDB has no {endpoint}", status)
    return TMDBError(f"TMDB answered {status} for {endpoint}", status)


def _backoff(attempt: int, retry_after: float | None) -> float:
    """Honour the server's request, else back off exponentially with full jitter."""
    if retry_after is not None:
        return min(max(retry_after, 0.0), MAX_BACKOFF_SECONDS)
    return random.uniform(0, min(MAX_BACKOFF_SECONDS, 0.5 * 2**attempt))


def _trailer_url(videos: Any) -> str | None:
    """Prefer an official YouTube trailer, then any trailer."""
    results = videos.get("results") if isinstance(videos, dict) else None
    trailers = [
        video
        for video in results or ()
        if video.get("site") == "YouTube" and video.get("type") == "Trailer" and video.get("key")
    ]
    if not trailers:
        return None
    best = max(trailers, key=lambda video: bool(video.get("official")))
    return f"https://www.youtube.com/watch?v={best['key']}"
