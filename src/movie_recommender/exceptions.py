"""Exception hierarchy.

Everything the package raises on purpose derives from ``MovieRecommenderError`` so that the
command line, the API and the UI can each translate failures in one place while genuine bugs
still surface as ordinary Python exceptions.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path


class MovieRecommenderError(Exception):
    """Base class for all expected failures."""


class ConfigError(MovieRecommenderError):
    """A setting is missing or has an unusable value."""


class DataError(MovieRecommenderError):
    """Input data cannot be used."""


class DatasetNotFoundError(DataError):
    """A required dataset file is absent."""

    def __init__(self, path: Path, hint: str = "") -> None:
        self.path = path
        message = f"dataset file not found: {path}"
        super().__init__(f"{message} ({hint})" if hint else message)


class SchemaError(DataError):
    """A table does not have the expected columns or types."""

    def __init__(self, table: str, problems: Sequence[str]) -> None:
        self.table = table
        self.problems = tuple(problems)
        super().__init__(f"{table}: " + "; ".join(self.problems))


class ImportFormatError(DataError):
    """A user-supplied export (Letterboxd, IMDb, ...) could not be understood."""


class ArtifactError(MovieRecommenderError):
    """A built model artifact is missing, damaged or incompatible."""


class ArtifactNotFoundError(ArtifactError):
    """No artifact exists at the requested location."""


class ArtifactCorruptError(ArtifactError):
    """An artifact's contents do not match its manifest."""


class NotFittedError(MovieRecommenderError):
    """A model was used before being fitted or loaded."""

    def __init__(self, model: str) -> None:
        super().__init__(f"{model} must be fitted before it can score movies")


class MovieNotFoundError(MovieRecommenderError):
    """A title or id is not in the catalogue."""

    def __init__(self, query: str | int, suggestions: Sequence[str] = ()) -> None:
        self.query = query
        self.suggestions = tuple(suggestions)
        message = f"no movie matches {query!r}"
        if self.suggestions:
            message += "; did you mean " + ", ".join(repr(s) for s in self.suggestions) + "?"
        super().__init__(message)


class QuerySyntaxError(MovieRecommenderError):
    """A search expression is malformed."""

    def __init__(self, message: str, position: int) -> None:
        self.position = position
        super().__init__(f"{message} (at character {position + 1})")


class StorageError(MovieRecommenderError):
    """The user database rejected an operation."""


class UserNotFoundError(StorageError):
    """No user has the requested id or name."""

    def __init__(self, user: str | int) -> None:
        self.user = user
        super().__init__(f"no such user: {user!r}")


class DuplicateError(StorageError):
    """A uniqueness rule would be broken."""


class TMDBError(MovieRecommenderError):
    """The TMDB API returned an error or could not be reached."""

    def __init__(self, message: str, status: int | None = None) -> None:
        self.status = status
        super().__init__(message)


class TMDBAuthError(TMDBError):
    """The TMDB credentials are missing or rejected."""


class TMDBNotFoundError(TMDBError):
    """TMDB has no such resource."""
