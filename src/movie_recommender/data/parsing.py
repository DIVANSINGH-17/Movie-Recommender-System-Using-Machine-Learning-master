"""Parsers for the JSON-encoded cells in the TMDB CSV files.

TMDB's export stores genres, keywords, cast and crew as JSON arrays inside CSV cells. Some
mirrors of the dataset were re-saved from Python and contain ``repr`` output instead, so both
forms are accepted. Damaged cells yield an empty result: one bad row should not stop a build,
and the quality report counts them.
"""

from __future__ import annotations

import ast
import json
import math
from collections.abc import Iterable
from datetime import date
from typing import Any

EARLIEST_FILM_YEAR = 1874


def is_missing(value: Any) -> bool:
    """True for None, NaN and blank strings."""
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    return isinstance(value, str) and not value.strip()


def parse_records(cell: Any) -> list[dict[str, Any]]:
    """Decode a cell holding a list of objects; anything else gives an empty list."""
    if isinstance(cell, list):
        decoded = cell
    elif is_missing(cell) or not isinstance(cell, str):
        return []
    else:
        decoded = _decode(cell)
    if not isinstance(decoded, list):
        return []
    return [item for item in decoded if isinstance(item, dict)]


def is_malformed(cell: Any) -> bool:
    """True when a cell has content that cannot be decoded as a list."""
    if is_missing(cell) or isinstance(cell, list):
        return False
    return not isinstance(cell, str) or not isinstance(_decode(cell), list)


def _decode(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None


def unique(values: Iterable[str]) -> tuple[str, ...]:
    """Drop blanks and repeats, keeping first-seen order."""
    return tuple(dict.fromkeys(cleaned for value in values if (cleaned := value.strip())))


def parse_names(cell: Any) -> tuple[str, ...]:
    """Names from a genres or keywords cell."""
    return unique(str(record.get("name", "")) for record in parse_records(cell))


def parse_cast(cell: Any, limit: int | None = None) -> tuple[str, ...]:
    """Actor names in billing order.

    Records are sorted by TMDB's ``order`` field because the array order is not guaranteed to
    follow the credits.
    """
    records = parse_records(cell)
    billed = sorted(records, key=lambda record: _billing_position(record.get("order")))
    names = unique(str(record.get("name", "")) for record in billed)
    return names if limit is None else names[:limit]


def _billing_position(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.inf


def parse_directors(cell: Any) -> tuple[str, ...]:
    """Every credited director, so co-directed films keep both names."""
    return unique(
        str(record.get("name", ""))
        for record in parse_records(cell)
        if record.get("job") == "Director"
    )


def parse_year(cell: Any) -> int | None:
    """Release year from an ISO date, a bare year or a number."""
    if is_missing(cell):
        return None
    text = str(cell).strip()
    try:
        year = int(float(text)) if text.replace(".", "", 1).isdigit() else int(text[:4])
    except ValueError:
        return None
    return year if EARLIEST_FILM_YEAR <= year <= date.today().year + 10 else None


def parse_int(cell: Any, default: int | None = None) -> int | None:
    number = parse_float(cell, None)
    return default if number is None else int(number)


def parse_float(cell: Any, default: float | None = 0.0) -> float | None:
    if is_missing(cell):
        return default
    try:
        number = float(cell)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def parse_text(cell: Any) -> str:
    """Collapse whitespace; missing values become an empty string."""
    return "" if is_missing(cell) else " ".join(str(cell).split())
