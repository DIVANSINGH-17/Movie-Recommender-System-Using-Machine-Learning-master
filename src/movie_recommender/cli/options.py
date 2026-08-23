"""Argument groups shared by several commands."""

from __future__ import annotations

import argparse

from movie_recommender.models import validate_stars
from movie_recommender.ranking.filters import MovieFilter
from movie_recommender.service.recommendation import Mode, Request


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def fraction(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def stars(text: str) -> float:
    try:
        return validate_stars(float(text))
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def span(text: str) -> tuple[int | None, int | None]:
    """Parse "1990-1999", "1990-", "-1999" or a single number."""
    low, separator, high = text.partition("-")
    try:
        first = int(low) if low else None
        last = (int(high) if high else None) if separator else first
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a range such as 1990-1999") from None
    if first is None and last is None:
        raise argparse.ArgumentTypeError("a range needs at least one end")
    if first is not None and last is not None and first > last:
        raise argparse.ArgumentTypeError(f"{text!r} is reversed")
    return first, last


def movie_reference(text: str) -> int | str:
    """``id:603`` names a TMDB id; anything else is a title.

    A bare number is treated as a title because films such as "300" and "2012" exist.
    """
    prefix, _, number = text.partition(":")
    if prefix.casefold() == "id" and number.isdigit():
        return int(number)
    return text


def add_json(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")


def add_request_options(parser: argparse.ArgumentParser) -> None:
    """Options that control a recommendation list."""
    parser.add_argument("-n", "--count", type=positive_int, default=10, help="how many to show")
    parser.add_argument(
        "--mode",
        type=Mode,
        choices=list(Mode),
        default=Mode.HYBRID,
        help="which models to use (default: %(default)s)",
    )
    parser.add_argument(
        "--diversity",
        type=fraction,
        help="0 for the closest matches, 1 for the most varied list",
    )
    group = parser.add_argument_group("filters")
    group.add_argument("--genre", action="append", default=[], help="require a genre (repeatable)")
    group.add_argument("--not-genre", action="append", default=[], help="exclude a genre")
    group.add_argument("--person", action="append", default=[], help="require a cast member or director")
    group.add_argument("--language", action="append", default=[], help="original language code")
    group.add_argument("--years", type=span, default=(None, None), metavar="FROM-TO")
    group.add_argument("--runtime", type=span, default=(None, None), metavar="MIN-MAX")
    group.add_argument("--min-rating", type=float, help="lowest TMDB average, 0 to 10")
    group.add_argument("--min-votes", type=int, help="fewest TMDB votes")


def request_from(arguments: argparse.Namespace) -> Request:
    return Request(
        count=arguments.count,
        mode=arguments.mode,
        diversity=arguments.diversity,
        movie_filter=MovieFilter(
            genres=tuple(arguments.genre),
            exclude_genres=tuple(arguments.not_genre),
            people=tuple(arguments.person),
            languages=tuple(arguments.language),
            min_year=arguments.years[0],
            max_year=arguments.years[1],
            min_runtime=arguments.runtime[0],
            max_runtime=arguments.runtime[1],
            min_rating=arguments.min_rating,
            min_votes=arguments.min_votes,
        ),
    )
