"""Cross-cutting request handling."""

from __future__ import annotations

import logging
import math
import re
import threading
import time
import uuid
from collections import OrderedDict

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from movie_recommender.api.metrics import RequestMetrics
from movie_recommender.tmdb.ratelimit import TokenBucket

logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
_ACCEPTABLE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
UNLIMITED_PATHS = frozenset({"/health", "/metrics"})


class RequestContextMiddleware:
    """Gives each request an id, then logs and measures it.

    Written against ASGI directly because Starlette's ``BaseHTTPMiddleware`` buffers responses
    through an extra task. A caller's own id is kept if it is safe to write to a log.
    """

    def __init__(self, app: ASGIApp, metrics: RequestMetrics) -> None:
        self._app = app
        self._metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        supplied = Headers(scope=scope).get(REQUEST_ID_HEADER, "")
        request_id = supplied if _ACCEPTABLE_ID.match(supplied) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        status = 500
        started = time.perf_counter()

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self._app(scope, receive, send_with_id)
        finally:
            seconds = time.perf_counter() - started
            route = getattr(scope.get("route"), "path", "unmatched")
            self._metrics.observe(scope["method"], route, status, seconds)
            logger.info(
                "request",
                extra={
                    "method": scope["method"],
                    "path": scope["path"],
                    "status": status,
                    "ms": round(seconds * 1000, 1),
                    "request_id": request_id,
                },
            )


class RateLimitMiddleware:
    """Limits requests per client address.

    Buckets live in this process, so with several workers the effective limit is multiplied by
    their number. Forwarding headers are ignored because clients can forge them; behind a proxy,
    configure the server to rewrite the client address instead.
    """

    MAX_CLIENTS = 10_000

    def __init__(self, app: ASGIApp, requests_per_minute: int) -> None:
        self._app = app
        self._rate = requests_per_minute / 60
        self._burst = max(1, requests_per_minute // 4)
        self._buckets: OrderedDict[str, TokenBucket] = OrderedDict()
        self._lock = threading.Lock()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in UNLIMITED_PATHS:
            await self._app(scope, receive, send)
            return
        client = scope.get("client")
        bucket = self._bucket(client[0] if client else "unknown")
        if bucket.try_acquire():
            await self._app(scope, receive, send)
            return
        wait = math.ceil(bucket.seconds_until_available())
        response = JSONResponse(
            {
                "error": "rate_limited",
                "message": f"too many requests, try again in {wait} s",
                "request_id": scope.get("state", {}).get("request_id", ""),
            },
            status_code=429,
            headers={"Retry-After": str(wait)},
        )
        await response(scope, receive, send)

    def _bucket(self, client: str) -> TokenBucket:
        with self._lock:
            bucket = self._buckets.get(client)
            if bucket is None:
                bucket = self._buckets[client] = TokenBucket(self._rate, self._burst)
                if len(self._buckets) > self.MAX_CLIENTS:
                    self._buckets.popitem(last=False)
            else:
                self._buckets.move_to_end(client)
            return bucket
