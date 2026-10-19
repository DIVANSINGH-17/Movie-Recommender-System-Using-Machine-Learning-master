"""Translating exceptions into consistent JSON errors."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from movie_recommender.api.schemas import ErrorOut
from movie_recommender.exceptions import (
    ArtifactError,
    DuplicateError,
    ImportFormatError,
    MovieNotFoundError,
    MovieRecommenderError,
    QuerySyntaxError,
    StorageError,
    TMDBError,
    UserNotFoundError,
)

logger = logging.getLogger(__name__)

# The first matching entry wins, so subclasses come before their bases.
_STATUS: tuple[tuple[type[MovieRecommenderError], int, str], ...] = (
    (MovieNotFoundError, 404, "movie_not_found"),
    (UserNotFoundError, 404, "user_not_found"),
    (DuplicateError, 409, "already_exists"),
    (QuerySyntaxError, 422, "invalid_query"),
    (ImportFormatError, 422, "unreadable_import"),
    (StorageError, 422, "rejected"),
    (TMDBError, 502, "upstream_failed"),
    (ArtifactError, 503, "model_unavailable"),
)


def _respond(request: Request, status: int, code: str, message: str, **extra) -> JSONResponse:
    body = ErrorOut(
        error=code,
        message=message,
        request_id=getattr(request.state, "request_id", ""),
        **extra,
    )
    return JSONResponse(body.model_dump(exclude_none=True), status_code=status)


async def _expected(request: Request, error: Exception) -> JSONResponse:
    match = next((entry for entry in _STATUS if isinstance(error, entry[0])), None)
    if match is None:
        return await _unexpected(request, error)
    _, status, code = match
    extra = {}
    if isinstance(error, MovieNotFoundError):
        extra["suggestions"] = list(error.suggestions)
    if isinstance(error, QuerySyntaxError):
        extra["position"] = error.position
    return _respond(request, status, code, str(error), **extra)


async def _invalid(request: Request, error: Exception) -> JSONResponse:
    """Condense validation errors to one line instead of FastAPI's nested structure."""
    assert isinstance(error, RequestValidationError)
    problems = [
        f"{'.'.join(str(part) for part in item['loc'][1:]) or 'body'}: {item['msg']}"
        for item in error.errors()
    ]
    return _respond(request, 422, "invalid_request", "; ".join(problems))


async def _http(request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, HTTPException)
    codes = {401: "unauthorised", 403: "forbidden", 404: "not_found", 405: "method_not_allowed"}
    code = codes.get(error.status_code, "http_error")
    response = _respond(request, error.status_code, code, str(error.detail))
    response.headers.update(error.headers or {})
    return response


async def _bad_value(request: Request, error: Exception) -> JSONResponse:
    return _respond(request, 422, "invalid_request", str(error))


async def _unexpected(request: Request, error: Exception) -> JSONResponse:
    """Log the details, and tell the client only where to find them."""
    request_id = getattr(request.state, "request_id", "")
    logger.error("unhandled error", exc_info=error, extra={"request_id": request_id})
    return _respond(request, 500, "internal_error", "something went wrong on our side")


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(MovieRecommenderError, _expected)
    app.add_exception_handler(RequestValidationError, _invalid)
    app.add_exception_handler(HTTPException, _http)
    app.add_exception_handler(InvalidParameter, _bad_value)
    app.add_exception_handler(Exception, _unexpected)


class InvalidParameter(ValueError):
    """Parameters that are valid one by one but not together, such as a reversed year range."""
