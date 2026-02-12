"""Data quality report for a catalogue.

Schema validation answers "can this be processed at all"; this module answers "how good is it",
which is what explains poor recommendations for particular films.
"""

from __future__ import annotations

import enum
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pandas as pd

from movie_recommender.data import parsing
from movie_recommender.data.loader import RawTMDB
from movie_recommender.models import Movie


class Severity(enum.IntEnum):
    INFO = 0
    WARNING = 1
    ERROR = 2


@dataclass(frozen=True, slots=True)
class Finding:
    severity: Severity
    check: str
    message: str
    examples: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FieldCoverage:
    field: str
    present: int
    total: int

    @property
    def share(self) -> float:
        return self.present / self.total if self.total else 0.0


@dataclass(frozen=True, slots=True)
class QualityReport:
    movie_count: int
    coverage: tuple[FieldCoverage, ...]
    findings: tuple[Finding, ...]

    @property
    def worst(self) -> Severity:
        return max((finding.severity for finding in self.findings), default=Severity.INFO)


_FIELDS: dict[str, Callable[[Movie], object]] = {
    "overview": lambda m: m.overview,
    "genres": lambda m: m.genres,
    "keywords": lambda m: m.keywords,
    "cast": lambda m: m.cast,
    "directors": lambda m: m.directors,
    "year": lambda m: m.year,
    "runtime": lambda m: m.runtime,
    "votes": lambda m: m.vote_count,
}

# Below these shares the corresponding signal is too sparse to rely on.
_COVERAGE_FLOORS = {
    "overview": 0.95,
    "genres": 0.95,
    "keywords": 0.8,
    "cast": 0.9,
    "directors": 0.9,
    "year": 0.95,
}

_EXAMPLE_LIMIT = 5


def assess(movies: Sequence[Movie]) -> QualityReport:
    """Run every catalogue check."""
    coverage = tuple(
        FieldCoverage(name, sum(1 for movie in movies if getter(movie)), len(movies))
        for name, getter in _FIELDS.items()
    )
    findings = [
        *_coverage_findings(coverage),
        *_repeated_titles(movies),
        *_thin_records(movies),
        *_vote_findings(movies),
        *_year_outliers(movies),
    ]
    findings.sort(key=lambda finding: -finding.severity)
    return QualityReport(len(movies), coverage, tuple(findings))


def malformed_cells(raw: RawTMDB) -> dict[str, int]:
    """Count undecodable JSON cells per source column, which cleaning silently empties."""
    columns: dict[str, pd.Series] = {
        "genres": raw.movies["genres"],
        "keywords": raw.movies["keywords"],
        "cast": raw.credits["cast"],
        "crew": raw.credits["crew"],
    }
    return {name: int(values.map(parsing.is_malformed).sum()) for name, values in columns.items()}


def _coverage_findings(coverage: Sequence[FieldCoverage]) -> list[Finding]:
    findings = []
    for item in coverage:
        floor = _COVERAGE_FLOORS.get(item.field)
        if floor is None or item.share >= floor:
            continue
        severity = Severity.ERROR if item.share < floor / 2 else Severity.WARNING
        findings.append(
            Finding(
                severity,
                "coverage",
                f"{item.field} is present for {item.share:.1%} of movies, expected {floor:.0%}",
            )
        )
    return findings


def _repeated_titles(movies: Sequence[Movie]) -> list[Finding]:
    """Remakes are fine; the same title in the same year is probably a duplicate record."""
    by_title: defaultdict[str, list[Movie]] = defaultdict(list)
    for movie in movies:
        by_title[movie.title.casefold()].append(movie)
    shared = [group for group in by_title.values() if len(group) > 1]
    if not shared:
        return []

    findings = [
        Finding(
            Severity.INFO,
            "shared titles",
            f"{len(shared)} titles are used by more than one movie",
            tuple(group[0].title for group in shared[:_EXAMPLE_LIMIT]),
        )
    ]
    suspicious = [
        group[0].label
        for group in shared
        if any(count > 1 for count in Counter(movie.year for movie in group).values())
    ]
    if suspicious:
        findings.append(
            Finding(
                Severity.WARNING,
                "possible duplicates",
                f"{len(suspicious)} titles repeat within a single year",
                tuple(suspicious[:_EXAMPLE_LIMIT]),
            )
        )
    return findings


def _thin_records(movies: Sequence[Movie]) -> list[Finding]:
    """Movies whose only signal is a genre match everything else in that genre."""
    thin = [m.label for m in movies if not m.keywords and not m.directors and not m.overview]
    if not thin:
        return []
    return [
        Finding(
            Severity.WARNING,
            "thin records",
            f"{len(thin)} movies have no overview, keywords or director",
            tuple(thin[:_EXAMPLE_LIMIT]),
        )
    ]


def _vote_findings(movies: Sequence[Movie]) -> list[Finding]:
    counts = [movie.vote_count for movie in movies]
    if not any(counts):
        return [
            Finding(
                Severity.WARNING,
                "votes",
                "no vote counts are available, so popularity ranking falls back to raw averages",
            )
        ]
    extreme = [
        movie.label
        for movie in movies
        if movie.vote_count and movie.vote_count < 5 and movie.vote_average >= 9
    ]
    findings = [
        Finding(
            Severity.INFO, "votes", f"the median movie has {statistics.median(counts):.0f} votes"
        )
    ]
    if extreme:
        findings.append(
            Finding(
                Severity.INFO,
                "unreliable averages",
                f"{len(extreme)} movies score 9 or more from fewer than five votes",
                tuple(extreme[:_EXAMPLE_LIMIT]),
            )
        )
    return findings


def _year_outliers(movies: Sequence[Movie]) -> list[Finding]:
    years = [movie.year for movie in movies if movie.year]
    if len(years) < 10:
        return []
    first, *_ = statistics.quantiles(years, n=100)
    old = [movie.label for movie in movies if movie.year and movie.year < first]
    return [
        Finding(
            Severity.INFO,
            "years",
            f"releases span {min(years)}-{max(years)}; 99% are from {first:.0f} or later",
            tuple(old[:_EXAMPLE_LIMIT]),
        )
    ]
