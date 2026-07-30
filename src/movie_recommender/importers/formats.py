"""Readers for the export formats of particular services."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Callable, Iterator

from movie_recommender.data.parsing import parse_year
from movie_recommender.exceptions import ImportFormatError
from movie_recommender.importers.base import (
    MAX_EXPORT_BYTES,
    ExternalRating,
    parse_date,
    parse_number,
    read_rows,
)

IMDB_FILM_TYPES = frozenset({"movie", "tvmovie", "tv movie", "video", "short", "tvshort", ""})


def read_letterboxd(content: bytes) -> list[ExternalRating]:
    """Letterboxd's ``ratings.csv``, on its own or inside the full account export."""
    if zipfile.is_zipfile(io.BytesIO(content)):
        content = _extract(content, "ratings.csv")
    return list(_letterboxd_rows(content))


def _letterboxd_rows(content: bytes) -> Iterator[ExternalRating]:
    for row in read_rows(content, ("Name", "Year", "Rating")):
        stars = parse_number(row["Rating"])
        if row["Name"] and stars is not None and 0.5 <= stars <= 5:
            yield ExternalRating(
                title=row["Name"],
                year=parse_year(row["Year"]),
                stars=_to_half_star(stars),
                rated_at=parse_date(row.get("Date", "")),
            )


def read_imdb(content: bytes) -> list[ExternalRating]:
    """IMDb's ratings export. Its 1-10 scale maps exactly onto half stars."""
    ratings = []
    for row in read_rows(content, ("Title", "Year", "Your Rating")):
        if row.get("Title Type", "").casefold() not in IMDB_FILM_TYPES:
            continue
        score = parse_number(row["Your Rating"])
        if row["Title"] and score is not None and 1 <= score <= 10:
            ratings.append(
                ExternalRating(
                    title=row["Title"],
                    year=parse_year(row["Year"]),
                    stars=_to_half_star(score / 2),
                    rated_at=parse_date(row.get("Date Rated", "")),
                )
            )
    return ratings


def read_generic(content: bytes) -> list[ExternalRating]:
    """A plain ``title,year,stars`` file, which is also what this application exports."""
    ratings = []
    for row in read_rows(content, ("title", "stars")):
        stars = parse_number(row["stars"])
        if row["title"] and stars is not None and 0.5 <= stars <= 5:
            ratings.append(
                ExternalRating(
                    title=row["title"],
                    year=parse_year(row.get("year", "")),
                    stars=_to_half_star(stars),
                    rated_at=parse_date(row.get("rated_at", "")),
                )
            )
    return ratings


READERS: dict[str, Callable[[bytes], list[ExternalRating]]] = {
    "letterboxd": read_letterboxd,
    "imdb": read_imdb,
    "csv": read_generic,
}


def read_export(content: bytes, service: str | None = None) -> list[ExternalRating]:
    """Read an export, working out which service it came from unless told."""
    if service is not None:
        try:
            reader = READERS[service]
        except KeyError:
            known = ", ".join(READERS)
            raise ImportFormatError(f"unknown service {service!r}, expected {known}") from None
        ratings = reader(content)
    else:
        ratings = _detect_and_read(content)
    if not ratings:
        raise ImportFormatError("the file contains no movie ratings")
    return ratings


def _detect_and_read(content: bytes) -> list[ExternalRating]:
    for reader in READERS.values():
        try:
            return reader(content)
        except ImportFormatError:
            continue
    raise ImportFormatError(
        "unrecognised file; expected a Letterboxd or IMDb ratings export, "
        "or a CSV with title, year and stars columns"
    )


def _extract(archive: bytes, name: str) -> bytes:
    """Read one file from a zip without trusting the size its header claims."""
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle, bundle.open(name) as member:
            content = member.read(MAX_EXPORT_BYTES + 1)
    except KeyError:
        raise ImportFormatError(f"the archive has no {name}") from None
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as error:
        raise ImportFormatError(f"the archive cannot be read: {error}") from error
    if len(content) > MAX_EXPORT_BYTES:
        raise ImportFormatError(f"{name} is larger than 20 MB")
    return content


def _to_half_star(stars: float) -> float:
    return min(5.0, max(0.5, round(stars * 2) / 2))
