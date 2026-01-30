"""Logging setup and a small timing helper."""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from movie_recommender.config import LogSettings
from movie_recommender.exceptions import ConfigError

ROOT_LOGGER = "movie_recommender"

# Attributes present on every LogRecord; anything else arrived through ``extra=``.
_STANDARD_ATTRIBUTES = frozenset(
    vars(logging.LogRecord("", 0, "", 0, "", (), None)) | {"message", "asctime", "taskName"}
)


def _extras(record: logging.LogRecord) -> dict[str, Any]:
    return {k: v for k, v in vars(record).items() if k not in _STANDARD_ATTRIBUTES}


class JsonFormatter(logging.Formatter):
    """One JSON object per line, for log collectors."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            **_extras(record),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class TextFormatter(logging.Formatter):
    """Readable output with ``extra`` fields appended as key=value pairs."""

    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        extras = " ".join(f"{key}={value}" for key, value in _extras(record).items())
        return f"{line} [{extras}]" if extras else line


def configure_logging(settings: LogSettings) -> None:
    """Install one stderr handler on the package logger, replacing any earlier one."""
    level = logging.getLevelNamesMapping().get(settings.level.upper())
    if level is None:
        raise ConfigError(f"unknown log level: {settings.level!r}")
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter() if settings.json else TextFormatter())
    logger = logging.getLogger(ROOT_LOGGER)
    logger.handlers[:] = [handler]
    logger.setLevel(level)
    logger.propagate = False


@contextmanager
def timed(logger: logging.Logger, action: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """Log how long a block took.

    The yielded dict is added to the log record, so callers can attach results that are only
    known once the block has run. Failures are logged at the same place and re-raised.
    """
    started = time.perf_counter()
    details: dict[str, Any] = dict(fields)
    try:
        yield details
    except Exception:
        logger.warning("%s failed", action, extra={**details, "seconds": _since(started)})
        raise
    logger.info("%s finished", action, extra={**details, "seconds": _since(started)})


def _since(started: float) -> float:
    return round(time.perf_counter() - started, 3)
