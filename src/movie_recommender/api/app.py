"""Assembling the FastAPI application."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import PlainTextResponse

from movie_recommender import __version__
from movie_recommender.api.dependencies import App
from movie_recommender.api.errors import install_error_handlers
from movie_recommender.api.metrics import RequestMetrics
from movie_recommender.api.middleware import RateLimitMiddleware, RequestContextMiddleware
from movie_recommender.api.routes import movies, recommendations, users
from movie_recommender.api.schemas import Health
from movie_recommender.config import Settings, load_settings
from movie_recommender.service.factory import Application, create_application

logger = logging.getLogger(__name__)

RELOAD_INTERVAL_SECONDS = 30.0


async def _maintain(application: Application) -> None:
    """Pick up newly published models and drop expired tokens while the server runs.

    The work happens in a thread because loading a model takes long enough to stall every other
    request. A failure is logged and retried: a bad build must not take down a server that is
    still holding a good one.
    """
    while True:
        await asyncio.sleep(RELOAD_INTERVAL_SECONDS)
        try:
            await asyncio.to_thread(application.recommendations.reload_if_changed)
            await asyncio.to_thread(application.library.tokens.purge_expired)
        except Exception:
            logger.exception("background maintenance failed")


def create_api(settings: Settings | None = None) -> FastAPI:
    """Create the application. Models load at startup rather than on import."""
    resolved = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        with create_application(resolved) as application:
            app.state.application = application
            maintenance = asyncio.create_task(_maintain(application))
            try:
                yield
            finally:
                maintenance.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await maintenance

    app = FastAPI(title="Movie Recommender", version=__version__, lifespan=lifespan)
    metrics = RequestMetrics()
    install_error_handlers(app)

    # Middleware added last runs first, so the request id exists before anything can reject.
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    if resolved.api.requests_per_minute:
        app.add_middleware(
            RateLimitMiddleware, requests_per_minute=resolved.api.requests_per_minute
        )
    if resolved.api.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(resolved.api.cors_origins),
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
            allow_headers=["Authorization", "Content-Type"],
        )
    app.add_middleware(RequestContextMiddleware, metrics=metrics)

    for module in (movies, recommendations, users):
        app.include_router(module.router)

    @app.get("/health", tags=["system"])
    def health(application: App) -> Health:
        engine = application.recommendations.engine
        return Health(
            status="ok", version=__version__, build=engine.build_id, movies=len(engine.catalog)
        )

    @app.get("/metrics", tags=["system"], response_class=PlainTextResponse)
    def show_metrics() -> str:
        return metrics.render()

    return app
