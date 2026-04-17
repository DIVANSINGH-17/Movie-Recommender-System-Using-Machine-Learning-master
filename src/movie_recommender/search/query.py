"""A small query language for browsing the catalogue.

Examples::

    genre:"science fiction" year:1980..1989 -genre:horror
    director:nolan rating:>=7.5 votes:>1000
    cast:"tom hanks" OR cast:"meg ryan"
    heist (genre:comedy OR genre:crime) runtime:<100

Terms are combined with AND unless joined by ``OR``; ``-`` negates a term or a group. Bare words
match the title, overview or keywords.
"""

from __future__ import annotations

import abc
import math
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from movie_recommender.exceptions import QuerySyntaxError
from movie_recommender.features.text import fold
from movie_recommender.models import Movie

_TOKEN = re.compile(
    r"""
    (?P<space>\s+)
  | (?P<open>\()
  | (?P<close>\))
  | (?P<not>-(?=[^\s)]))
  | (?P<field>[A-Za-z_]+):
  | (?P<quoted>"(?P<text>[^"]*)")
  | (?P<word>[^\s()"]+)
    """,
    re.VERBOSE,
)

_COMPARISON = re.compile(r"^(?P<op>>=|<=|>|<|=)?(?P<number>\d+(?:\.\d+)?)$")
_RANGE = re.compile(r"^(?P<low>\d+(?:\.\d+)?)?\.\.(?P<high>\d+(?:\.\d+)?)?$")

_TEXT_FIELDS: dict[str, Callable[[Movie], tuple[str, ...]]] = {
    "title": lambda m: (m.title,),
    "genre": lambda m: m.genres,
    "keyword": lambda m: m.keywords,
    "cast": lambda m: m.cast,
    "director": lambda m: m.directors,
    "person": lambda m: (*m.directors, *m.cast),
    "overview": lambda m: (m.overview,),
    "language": lambda m: (m.language,),
}
_NUMBER_FIELDS: dict[str, Callable[[Movie], float | None]] = {
    "year": lambda m: m.year,
    "runtime": lambda m: m.runtime,
    "rating": lambda m: m.vote_average,
    "votes": lambda m: m.vote_count,
}
_ALIASES = {
    "actor": "cast",
    "starring": "cast",
    "by": "director",
    "tag": "keyword",
    "lang": "language",
    "score": "rating",
    "length": "runtime",
}
FIELDS = tuple(sorted((*_TEXT_FIELDS, *_NUMBER_FIELDS)))


class Node(abc.ABC):
    """A parsed condition."""

    @abc.abstractmethod
    def matches(self, movie: Movie) -> bool: ...


@dataclass(frozen=True, slots=True)
class All(Node):
    parts: tuple[Node, ...]

    def matches(self, movie: Movie) -> bool:
        return all(part.matches(movie) for part in self.parts)


@dataclass(frozen=True, slots=True)
class Any(Node):
    parts: tuple[Node, ...]

    def matches(self, movie: Movie) -> bool:
        return any(part.matches(movie) for part in self.parts)


@dataclass(frozen=True, slots=True)
class Not(Node):
    part: Node

    def matches(self, movie: Movie) -> bool:
        return not self.part.matches(movie)


@dataclass(frozen=True, slots=True)
class TextTerm(Node):
    """Whole-word containment in one text field, or in the general fields when unnamed."""

    field: str | None
    text: str

    def matches(self, movie: Movie) -> bool:
        if self.field is not None:
            values = _TEXT_FIELDS[self.field](movie)
        else:
            values = (movie.title, movie.overview, *movie.keywords)
        needle = f" {_plain(self.text)}"
        return any(needle in f" {_plain(value)}" for value in values)


@dataclass(frozen=True, slots=True)
class NumberTerm(Node):
    """An inclusive range with optionally exclusive ends."""

    field: str
    low: float = -math.inf
    high: float = math.inf
    include_low: bool = True
    include_high: bool = True

    def matches(self, movie: Movie) -> bool:
        value = _NUMBER_FIELDS[self.field](movie)
        if value is None:
            return False
        above = value >= self.low if self.include_low else value > self.low
        below = value <= self.high if self.include_high else value < self.high
        return above and below


@dataclass(frozen=True, slots=True)
class Token:
    kind: str
    text: str
    position: int


def _plain(text: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", fold(text)).split())


def tokenize(query: str) -> Iterator[Token]:
    position = 0
    while position < len(query):
        match = _TOKEN.match(query, position)
        if match is None:
            # Only an unbalanced quote fails to match any alternative.
            raise QuerySyntaxError("missing closing quote", position)
        kind = "quoted" if match["quoted"] is not None else str(match.lastgroup)
        if kind == "quoted":
            yield Token(kind, match["text"], position)
        elif kind == "field":
            yield Token(kind, match["field"].lower(), position)
        elif kind != "space":
            yield Token(kind, match.group(), position)
        position = match.end()


class _Parser:
    """Recursive descent over: ``any := all (OR all)*``, ``all := unary+``."""

    def __init__(self, query: str) -> None:
        self._tokens = list(tokenize(query))
        self._index = 0
        self._end = len(query)

    def parse(self) -> Node:
        if not self._tokens:
            return All(())
        node = self._any()
        leftover = self._peek()
        if leftover is not None:
            raise QuerySyntaxError(f"unexpected {leftover.text!r}", leftover.position)
        return node

    def _peek(self) -> Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self) -> Token:
        token = self._peek()
        if token is None:
            raise QuerySyntaxError("the query ends too early", self._end)
        self._index += 1
        return token

    def _at_or(self) -> bool:
        token = self._peek()
        return token is not None and token.kind == "word" and token.text == "OR"

    def _any(self) -> Node:
        parts = [self._all()]
        while self._at_or():
            self._next()
            parts.append(self._all())
        return parts[0] if len(parts) == 1 else Any(tuple(parts))

    def _all(self) -> Node:
        parts: list[Node] = []
        while (token := self._peek()) is not None and token.kind != "close" and not self._at_or():
            if token.kind == "word" and token.text == "AND":
                self._next()
                continue
            parts.append(self._unary())
        if not parts:
            position = token.position if token else self._end
            raise QuerySyntaxError("expected a search term", position)
        return parts[0] if len(parts) == 1 else All(tuple(parts))

    def _unary(self) -> Node:
        token = self._next()
        if token.kind == "not":
            return Not(self._unary())
        if token.kind == "open":
            node = self._any()
            closing = self._peek()
            if closing is None or closing.kind != "close":
                raise QuerySyntaxError("missing closing parenthesis", token.position)
            self._next()
            return node
        if token.kind == "field":
            return self._field(token)
        return TextTerm(None, token.text)

    def _field(self, token: Token) -> Node:
        name = _ALIASES.get(token.text, token.text)
        if name not in _TEXT_FIELDS and name not in _NUMBER_FIELDS:
            raise QuerySyntaxError(
                f"unknown field {token.text!r}, expected one of {', '.join(FIELDS)}",
                token.position,
            )
        value = self._next()
        if value.kind not in ("word", "quoted") or not value.text:
            raise QuerySyntaxError(f"{token.text}: needs a value", token.position)
        if name in _TEXT_FIELDS:
            return TextTerm(name, value.text)
        return _number_term(name, value)


def _number_term(field: str, value: Token) -> NumberTerm:
    span = _RANGE.match(value.text)
    if span and (span["low"] or span["high"]):
        low = float(span["low"]) if span["low"] else -math.inf
        high = float(span["high"]) if span["high"] else math.inf
        if low > high:
            raise QuerySyntaxError(f"range {value.text!r} is reversed", value.position)
        return NumberTerm(field, low, high)

    comparison = _COMPARISON.match(value.text)
    if comparison is None:
        raise QuerySyntaxError(
            f"{field} needs a number, a comparison such as >=7 or a range such as 1990..1999",
            value.position,
        )
    number = float(comparison["number"])
    match comparison["op"]:
        case ">":
            return NumberTerm(field, low=number, include_low=False)
        case ">=":
            return NumberTerm(field, low=number)
        case "<":
            return NumberTerm(field, high=number, include_high=False)
        case "<=":
            return NumberTerm(field, high=number)
        case _:
            return NumberTerm(field, number, number)


def parse_query(query: str) -> Node:
    """Parse a query; an empty one matches everything."""
    return _Parser(query).parse()
