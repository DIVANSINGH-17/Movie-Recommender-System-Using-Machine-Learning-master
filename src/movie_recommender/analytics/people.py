"""Directors, actors and who works with whom."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

from movie_recommender.catalog import MovieCatalog
from movie_recommender.models import Movie


@dataclass(frozen=True, slots=True)
class PersonSummary:
    name: str
    directed: tuple[Movie, ...]
    acted_in: tuple[Movie, ...]
    genres: tuple[tuple[str, int], ...]
    collaborators: tuple[tuple[str, int], ...]
    average_rating: float

    @property
    def years_active(self) -> tuple[int, int] | None:
        years = [movie.year for movie in (*self.directed, *self.acted_in) if movie.year]
        return (min(years), max(years)) if years else None


def describe_person(catalog: MovieCatalog, name: str) -> PersonSummary | None:
    """A filmography within the catalogue, or None if the person is not credited in it."""
    wanted = name.strip().casefold()
    films = [
        movie
        for movie, credited in zip(catalog, catalog.person_mask(name), strict=True)
        if credited
    ]
    if not films:
        return None

    def includes(names: tuple[str, ...]) -> bool:
        return any(candidate.casefold() == wanted for candidate in names)

    collaborators = Counter(
        other
        for movie in films
        for other in {*movie.directors, *movie.cast}
        if other.casefold() != wanted
    )
    credited_as = next(
        person
        for movie in films
        for person in (*movie.directors, *movie.cast)
        if person.casefold() == wanted
    )
    rated = [movie.vote_average for movie in films if movie.vote_average > 0]
    return PersonSummary(
        name=credited_as,
        directed=_newest_first(movie for movie in films if includes(movie.directors)),
        acted_in=_newest_first(movie for movie in films if includes(movie.cast)),
        genres=tuple(Counter(g for movie in films for g in movie.genres).most_common(5)),
        collaborators=tuple(_repeated(collaborators, 10)),
        average_rating=sum(rated) / len(rated) if rated else 0.0,
    )


def _newest_first(movies) -> tuple[Movie, ...]:
    return tuple(sorted(movies, key=lambda movie: -(movie.year or 0)))


def _repeated(counter: Counter[str], limit: int) -> list[tuple[str, int]]:
    """Working together once is ordinary; only repeat collaborations are interesting."""
    return [(name, count) for name, count in counter.most_common(limit) if count > 1]


def top_directors(
    catalog: MovieCatalog, minimum_films: int = 4, limit: int = 20
) -> list[tuple[str, int, float]]:
    """Directors by mean rating as ``(name, films, average)``."""
    ratings: defaultdict[str, list[float]] = defaultdict(list)
    for movie in catalog:
        if movie.vote_average > 0:
            for director in movie.directors:
                ratings[director].append(movie.vote_average)
    ranked = [
        (name, len(values), sum(values) / len(values))
        for name, values in ratings.items()
        if len(values) >= minimum_films
    ]
    ranked.sort(key=lambda item: (-item[2], -item[1], item[0]))
    return ranked[:limit]


def frequent_pairs(
    catalog: MovieCatalog, billed: int = 5, limit: int = 20
) -> list[tuple[str, str, int]]:
    """Pairs of leading actors who appear together most often."""
    pairs: Counter[tuple[str, str]] = Counter()
    for movie in catalog:
        pairs.update(combinations(sorted(set(movie.cast[:billed])), 2))
    return [(a, b, count) for (a, b), count in pairs.most_common(limit) if count > 1]
