"""Title lookup that tolerates typos, missing articles and partial input."""

from __future__ import annotations

import bisect
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from movie_recommender.catalog import MovieCatalog
from movie_recommender.exceptions import MovieNotFoundError
from movie_recommender.features.text import title_key
from movie_recommender.models import Movie

_TRAILING_YEAR = re.compile(r"^(?P<title>.+?)\s*[\(\[]?(?P<year>(?:18|19|20)\d{2})[\)\]]?$")

# Fuzzy matches below this are usually unrelated titles that happen to share a few letters.
MIN_SIMILARITY = 0.3
CONFIDENT_SIMILARITY = 0.72
CLEAR_LEAD = 0.08


@dataclass(frozen=True, slots=True)
class TitleMatch:
    movie: Movie
    score: float


def trigrams(key: str) -> Counter[str]:
    """Character trigrams, padded so that the start of the title counts for more."""
    padded = f"  {key} "
    return Counter(padded[i : i + 3] for i in range(len(padded) - 2))


def split_year(query: str) -> tuple[str, int | None]:
    """Separate a trailing year: "Dune (2021)" and "dune 2021" both give ("dune", 2021)."""
    match = _TRAILING_YEAR.match(query.strip())
    if match is None:
        return query.strip(), None
    return match["title"].strip(), int(match["year"])


class TitleIndex:
    """Trigram index with exact and prefix lookups over the same normalised keys."""

    def __init__(self, catalog: MovieCatalog) -> None:
        self._catalog = catalog
        self._keys = [title_key(movie.title) for movie in catalog]
        self._exact: defaultdict[str, list[int]] = defaultdict(list)
        self._postings: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)
        self._sizes: list[int] = []
        for position, key in enumerate(self._keys):
            grams = trigrams(key)
            self._exact[key].append(position)
            self._sizes.append(grams.total())
            for gram, count in grams.items():
                self._postings[gram].append((position, count))
        self._prefixes = sorted(self._prefix_entries())

    def _prefix_entries(self):
        """Every word boundary is a completion point, so "knight" can reach "The Dark Knight"."""
        for position, key in enumerate(self._keys):
            parts = key.split()
            for start in range(len(parts)):
                yield " ".join(parts[start:]), start, position

    def search(self, query: str, limit: int = 10) -> list[TitleMatch]:
        """Titles similar to ``query``, best first."""
        title, year = split_year(query)
        matches = self._ranked(title, year)
        if year is not None:
            # The number may be part of the title ("Blade Runner 2049", "2012").
            whole = self._ranked(query, None)
            best = {match.movie.movie_id: match for match in matches}
            for match in whole:
                current = best.get(match.movie.movie_id)
                if current is None or match.score > current.score:
                    best[match.movie.movie_id] = match
            matches = sorted(best.values(), key=_by_score)
        return matches[:limit]

    def _ranked(self, title: str, year: int | None) -> list[TitleMatch]:
        key = title_key(title)
        if not key:
            return []
        grams = trigrams(key)
        size = grams.total()
        overlap: Counter[int] = Counter()
        for gram, count in grams.items():
            for position, other in self._postings.get(gram, ()):
                overlap[position] += min(count, other)

        matches = []
        for position, shared in overlap.items():
            score = 2 * shared / (size + self._sizes[position])
            if self._keys[position] == key:
                score = 1.0
            elif f" {key} " in f" {self._keys[position]} ":
                score = max(score, 0.75)
            movie = self._catalog[position]
            if year is not None:
                score *= _year_factor(movie.year, year)
            if score >= MIN_SIMILARITY:
                matches.append(TitleMatch(movie, score))
        matches.sort(key=_by_score)
        return matches

    def complete(self, prefix: str, limit: int = 8) -> list[Movie]:
        """Movies with a word sequence starting with ``prefix``, for type-ahead.

        Titles that begin with the prefix come before titles that contain it later, and within
        each group the most-voted film comes first.
        """
        key = title_key(prefix)
        if not key:
            return []
        found: dict[int, int] = {}
        index = bisect.bisect_left(self._prefixes, (key,))
        while index < len(self._prefixes) and self._prefixes[index][0].startswith(key):
            _, start, position = self._prefixes[index]
            found[position] = min(start, found.get(position, start))
            index += 1
        ordered = sorted(
            found, key=lambda p: (found[p] > 0, -self._catalog[p].vote_count, self._keys[p])
        )
        return [self._catalog[position] for position in ordered[:limit]]

    def resolve(self, query: str | int) -> Movie:
        """The one movie a person most likely means, or an error listing alternatives.

        A fuzzy match is accepted only when it is both close and clearly ahead of the runner-up;
        guessing wrong is worse than asking.
        """
        if isinstance(query, int):
            return self._catalog.get(query)
        title, year = split_year(query)
        for candidate, wanted_year in ((query, None), (title, year)):
            exact = [self._catalog[p] for p in self._exact.get(title_key(candidate), ())]
            if wanted_year is not None:
                exact = [movie for movie in exact if movie.year == wanted_year]
            if exact:
                return max(exact, key=lambda movie: (movie.vote_count, movie.year or 0))

        matches = self.search(query, limit=5)
        if matches and matches[0].score >= CONFIDENT_SIMILARITY:
            runner_up = matches[1].score if len(matches) > 1 else 0.0
            if matches[0].score - runner_up >= CLEAR_LEAD:
                return matches[0].movie
        raise MovieNotFoundError(query, [match.movie.label for match in matches[:3]])


def _year_factor(actual: int | None, wanted: int) -> float:
    """Release years differ between countries, so being one year off costs little."""
    if actual is None:
        return 0.7
    return math.exp(-abs(actual - wanted) / 4)


def _by_score(match: TitleMatch) -> tuple[float, int]:
    return (-match.score, -match.movie.vote_count)
