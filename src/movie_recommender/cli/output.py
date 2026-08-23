"""Terminal rendering."""

from __future__ import annotations

import json
import shutil
import sys
import unicodedata
from collections.abc import Iterable, Sequence
from typing import Any

from movie_recommender.models import Movie, Recommendation


def display_width(text: str) -> int:
    """Columns a string occupies: East Asian characters take two, combining marks none."""
    width = 0
    for character in text:
        if unicodedata.combining(character):
            continue
        width += 2 if unicodedata.east_asian_width(character) in "WF" else 1
    return width


def shorten(text: str, width: int) -> str:
    if display_width(text) <= width:
        return text
    kept, used = [], 0
    for character in text:
        size = display_width(character)
        if used + size > width - 1:
            break
        kept.append(character)
        used += size
    return "".join(kept).rstrip() + "…"


def table(header: Sequence[str], rows: Iterable[Sequence[Any]], right: Iterable[int] = ()) -> str:
    """Align rows in columns, shrinking the widest column to fit the terminal.

    ``right`` lists the indices of right-aligned columns.
    """
    cells = [[_text(value) for value in row] for row in rows]
    if not cells:
        return "(nothing to show)"
    widths = [
        max(display_width(row[index]) for row in [list(header), *cells])
        for index in range(len(header))
    ]
    available = shutil.get_terminal_size((100, 24)).columns
    overflow = sum(widths) + 2 * (len(widths) - 1) - available
    if overflow > 0 and sys.stdout.isatty():
        widest = widths.index(max(widths))
        widths[widest] = max(12, widths[widest] - overflow)

    aligned_right = set(right)

    def render(row: Sequence[str]) -> str:
        parts = []
        for index, value in enumerate(row):
            fitted = shorten(value, widths[index])
            padding = " " * (widths[index] - display_width(fitted))
            parts.append(padding + fitted if index in aligned_right else fitted + padding)
        return "  ".join(parts).rstrip()

    rule = "  ".join("-" * width for width in widths)
    return "\n".join([render(header), rule, *(render(row) for row in cells)])


def _text(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def bar(share: float, width: int = 20) -> str:
    filled = round(max(0.0, min(1.0, share)) * width)
    return "█" * filled + "·" * (width - filled)


def movies_table(movies: Iterable[Movie]) -> str:
    return table(
        ("id", "title", "year", "rating", "genres"),
        (
            (movie.movie_id, movie.title, movie.year, f"{movie.vote_average:.1f}", _genres(movie))
            for movie in movies
        ),
        right=(0, 2, 3),
    )


def recommendations_table(items: Iterable[Recommendation]) -> str:
    return table(
        ("#", "title", "year", "score", "why"),
        (
            (
                item.rank,
                item.movie.title,
                item.movie.year,
                f"{item.score:.3f}",
                "; ".join(reason.text for reason in item.reasons),
            )
            for item in items
        ),
        right=(0, 2, 3),
    )


def _genres(movie: Movie) -> str:
    return ", ".join(movie.genres[:3])


def recommendation_json(item: Recommendation) -> dict[str, Any]:
    return {
        "rank": item.rank,
        "score": round(item.score, 6),
        "movie_id": item.movie.movie_id,
        "title": item.movie.title,
        "year": item.movie.year,
        "reasons": [{"kind": reason.kind.value, "text": reason.text} for reason in item.reasons],
    }


def print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))
