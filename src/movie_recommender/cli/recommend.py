"""Commands that recommend or look up movies."""

from __future__ import annotations

import argparse

from movie_recommender.analytics.people import describe_person
from movie_recommender.cli import output
from movie_recommender.cli.options import (
    add_json,
    add_request_options,
    movie_reference,
    positive_int,
    request_from,
)
from movie_recommender.config import Settings
from movie_recommender.exceptions import UserNotFoundError
from movie_recommender.models import Recommendation, User
from movie_recommender.personal.group import GroupStrategy
from movie_recommender.search.engine import SortOrder
from movie_recommender.service.factory import Application, create_application


def register(commands: argparse._SubParsersAction) -> None:
    similar = commands.add_parser("similar", help="find movies like one or more others")
    similar.add_argument("movie", nargs="+", type=movie_reference, help="a title or id:NUMBER")
    add_request_options(similar)
    add_json(similar)
    similar.set_defaults(run=run_similar)

    personal = commands.add_parser("for", help="recommend for a user")
    personal.add_argument("user", nargs="+", help="user name; several names mean a group")
    personal.add_argument(
        "--strategy",
        type=GroupStrategy,
        choices=list(GroupStrategy),
        default=GroupStrategy.FAIR,
        help="how a group's tastes are combined (default: %(default)s)",
    )
    add_request_options(personal)
    add_json(personal)
    personal.set_defaults(run=run_for)

    popular = commands.add_parser("popular", help="list the best-regarded movies")
    add_request_options(popular)
    add_json(popular)
    popular.set_defaults(run=run_popular)

    between = commands.add_parser("between", help="find movies that sit between two others")
    between.add_argument("first", type=movie_reference)
    between.add_argument("second", type=movie_reference)
    between.add_argument("-n", "--count", type=positive_int, default=5)
    between.add_argument("--path", action="store_true", help="show a chain linking the two")
    between.set_defaults(run=run_between)

    search = commands.add_parser(
        "search",
        help="search the catalogue",
        epilog="example: search 'director:nolan year:2000..2010 -genre:war'",
    )
    search.add_argument("query", nargs="+")
    how = search.add_mutually_exclusive_group()
    how.add_argument("--title", action="store_true", help="fuzzy title search")
    how.add_argument("--plot", action="store_true", help="match a description of the story")
    search.add_argument("--sort", type=SortOrder, choices=list(SortOrder), default=SortOrder.BEST)
    search.add_argument("-n", "--count", type=positive_int, default=20)
    add_json(search)
    search.set_defaults(run=run_search)

    show = commands.add_parser("show", help="show everything known about a movie")
    show.add_argument("movie", type=movie_reference)
    add_json(show)
    show.set_defaults(run=run_show)

    person = commands.add_parser("person", help="show someone's films in the catalogue")
    person.add_argument("name", nargs="+")
    person.set_defaults(run=run_person)


def find_user(app: Application, name: str) -> User:
    user = app.library.users.find(name)
    if user is None:
        raise UserNotFoundError(name)
    return user


def _print(items: list[Recommendation], as_json: bool) -> int:
    if as_json:
        output.print_json([output.recommendation_json(item) for item in items])
    else:
        print(output.recommendations_table(items))
    return 0


def run_similar(arguments: argparse.Namespace, settings: Settings) -> int:
    with create_application(settings) as app:
        items = app.recommendations.similar_to(arguments.movie, request_from(arguments))
        return _print(items, arguments.json)


def run_popular(arguments: argparse.Namespace, settings: Settings) -> int:
    with create_application(settings) as app:
        return _print(app.recommendations.popular(request_from(arguments)), arguments.json)


def run_for(arguments: argparse.Namespace, settings: Settings) -> int:
    with create_application(settings) as app:
        users = [find_user(app, name) for name in arguments.user]
        request = request_from(arguments)
        if len(users) == 1:
            return _print(app.recommendations.for_user(users[0].user_id, request), arguments.json)

        items = app.recommendations.for_group(
            [user.user_id for user in users], request, arguments.strategy
        )
        if arguments.json:
            output.print_json(
                [
                    {
                        **output.recommendation_json(item.recommendation),
                        "members": {
                            user.name: round(score, 4)
                            for user, score in zip(users, item.member_scores, strict=True)
                        },
                    }
                    for item in items
                ]
            )
            return 0
        header = ("#", "title", "year", *(user.name for user in users))
        rows = (
            (
                item.recommendation.rank,
                item.recommendation.movie.title,
                item.recommendation.movie.year,
                *(f"{score:.0%}" for score in item.member_scores),
            )
            for item in items
        )
        print(output.table(header, rows, right=(0, 2, *range(3, len(header)))))
    return 0


def run_between(arguments: argparse.Namespace, settings: Settings) -> int:
    with create_application(settings) as app:
        service = app.recommendations
        if not arguments.path:
            items = service.between(arguments.first, arguments.second, arguments.count)
            return _print(items, as_json=False)
        path = service.path(arguments.first, arguments.second)
        if path is None:
            print("these movies are not connected")
            return 1
        print(path.movies[0].label)
        for movie, similarity in zip(path.movies[1:], path.similarities, strict=True):
            print(f"  {similarity:.2f} -> {movie.label}")
    return 0


def run_search(arguments: argparse.Namespace, settings: Settings) -> int:
    query = " ".join(arguments.query)
    with create_application(settings) as app:
        search = app.recommendations.engine.search
        total = None
        if arguments.title:
            movies = [match.movie for match in search.by_title(query, arguments.count)]
        elif arguments.plot:
            movies = [movie for movie, _ in search.by_plot(query, arguments.count)]
        else:
            page = search.browse(query, arguments.sort, arguments.count)
            movies, total = list(page.movies), page.total
        if arguments.json:
            output.print_json([movie.to_dict() for movie in movies])
            return 0
        print(output.movies_table(movies))
        if total is not None and total > len(movies):
            print(f"\nshowing {len(movies)} of {total}")
    return 0 if movies else 1


def run_show(arguments: argparse.Namespace, settings: Settings) -> int:
    with create_application(settings) as app:
        movie = app.recommendations.engine.search.titles.resolve(arguments.movie)
        if arguments.json:
            output.print_json(movie.to_dict())
            return 0
        facts = (
            ("TMDB id", movie.movie_id),
            ("Genres", ", ".join(movie.genres)),
            ("Directed by", ", ".join(movie.directors)),
            ("Cast", ", ".join(movie.cast[:6])),
            ("Runtime", f"{movie.runtime} min" if movie.runtime else ""),
            ("Rating", f"{movie.vote_average:.1f} from {movie.vote_count:,} votes"),
            ("Keywords", ", ".join(movie.keywords[:10])),
        )
        print(movie.label)
        for name, value in facts:
            if value:
                print(f"  {name:<12} {value}")
        if movie.overview:
            print(f"\n{movie.overview}")
    return 0


def run_person(arguments: argparse.Namespace, settings: Settings) -> int:
    name = " ".join(arguments.name)
    with create_application(settings) as app:
        person = describe_person(app.recommendations.engine.catalog, name)
    if person is None:
        print(f"nobody named {name!r} is credited in the catalogue")
        return 1
    years = person.years_active
    print(person.name + (f"  {years[0]}-{years[1]}" if years else ""))
    if person.genres:
        print("  mostly " + ", ".join(genre for genre, _ in person.genres[:3]))
    for heading, movies in (("Directed", person.directed), ("Appeared in", person.acted_in)):
        if movies:
            print(f"\n{heading}\n{output.movies_table(movies)}")
    if person.collaborators:
        print("\nOften works with")
        print(output.table(("name", "films"), person.collaborators, right=(1,)))
    return 0
