"""Commands that manage a user's own data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from movie_recommender.cli import output
from movie_recommender.cli.options import movie_reference, positive_int, stars
from movie_recommender.cli.recommend import find_user
from movie_recommender.config import Settings
from movie_recommender.importers.formats import READERS
from movie_recommender.models import Movie
from movie_recommender.service.factory import Application, create_application


def register(commands: argparse._SubParsersAction) -> None:
    user = commands.add_parser("user", help="create, list or delete users")
    actions = user.add_subparsers(dest="action", required=True)
    create = actions.add_parser("add", help="create a user")
    create.add_argument("name")
    create.set_defaults(run=run_user_add)
    actions.add_parser("list", help="list users").set_defaults(run=run_user_list)
    delete = actions.add_parser("delete", help="delete a user and all their data")
    delete.add_argument("name")
    delete.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    delete.set_defaults(run=run_user_delete)

    token = actions.add_parser("token", help="issue an API token, shown only once")
    token.add_argument("name")
    token.add_argument("--label", default="", help="what the token is for")
    token.add_argument("--days", type=positive_int, default=90, help="days until it expires")
    token.add_argument("--revoke-all", action="store_true", help="revoke every token instead")
    token.set_defaults(run=run_user_token)

    rate = commands.add_parser("rate", help="rate a movie")
    rate.add_argument("user")
    rate.add_argument("movie", type=movie_reference)
    rate.add_argument("stars", type=stars, help="0.5 to 5 in half steps")
    rate.set_defaults(run=run_rate)

    ratings = commands.add_parser("ratings", help="list or export a user's ratings")
    ratings.add_argument("user")
    ratings.add_argument("-n", "--count", type=positive_int, default=25)
    ratings.add_argument("--export", type=Path, metavar="FILE", help="write all ratings as CSV")
    ratings.set_defaults(run=run_ratings)

    importer = commands.add_parser("import", help="import ratings exported from another service")
    importer.add_argument("user")
    importer.add_argument("file", type=Path)
    importer.add_argument("--service", choices=sorted(READERS), help="detected when omitted")
    importer.add_argument("--overwrite", action="store_true", help="replace ratings already here")
    importer.set_defaults(run=run_import)

    watchlist = commands.add_parser("watchlist", help="show or change a watchlist")
    watchlist.add_argument("user")
    change = watchlist.add_mutually_exclusive_group()
    change.add_argument("--add", type=movie_reference, metavar="MOVIE")
    change.add_argument("--remove", type=movie_reference, metavar="MOVIE")
    watchlist.add_argument("--note", default="", help="note to store with --add")
    watchlist.set_defaults(run=run_watchlist)

    taste = commands.add_parser("taste", help="summarise what a user likes")
    taste.add_argument("user")
    taste.set_defaults(run=run_taste)


def _movie(app: Application, reference: int | str) -> Movie:
    return app.recommendations.engine.search.titles.resolve(reference)


def run_user_add(arguments: argparse.Namespace, settings: Settings) -> int:
    with create_application(settings) as app:
        user = app.library.users.create(arguments.name)
        print(f"created {user.name}")
        print("\nRate a few of these to get started:")
        print(output.movies_table(app.recommendations.onboarding(user.user_id, 10)))
    return 0


def run_user_list(arguments: argparse.Namespace, settings: Settings) -> int:
    with create_application(settings) as app:
        rows = [
            (user.name, len(app.library.ratings.of_user(user.user_id)), user.created_at.date())
            for user in app.library.users.all()
        ]
    print(output.table(("name", "ratings", "since"), rows, right=(1,)))
    return 0


def run_user_delete(arguments: argparse.Namespace, settings: Settings) -> int:
    with create_application(settings) as app:
        user = find_user(app, arguments.name)
        if not arguments.yes:
            count = len(app.library.ratings.of_user(user.user_id))
            if not sys.stdin.isatty():
                print("refusing to delete without --yes", file=sys.stderr)
                return 2
            answer = input(f"Delete {user.name} and {count} rating(s)? [y/N] ")
            if answer.strip().casefold() not in ("y", "yes"):
                print("nothing was deleted")
                return 1
        app.library.users.delete(user.user_id)
    print(f"deleted {user.name}")
    return 0


def run_user_token(arguments: argparse.Namespace, settings: Settings) -> int:
    with create_application(settings) as app:
        user = find_user(app, arguments.name)
        if arguments.revoke_all:
            print(f"revoked {app.library.tokens.revoke_all(user.user_id)} token(s)")
            return 0
        issued = app.library.tokens.issue(user.user_id, arguments.label, arguments.days)
    print(issued.secret)
    print(f"expires {issued.expires_at:%Y-%m-%d}; it cannot be shown again", file=sys.stderr)
    return 0


def run_rate(arguments: argparse.Namespace, settings: Settings) -> int:
    with create_application(settings) as app:
        user, movie = find_user(app, arguments.user), _movie(app, arguments.movie)
        previous = app.library.ratings.stars(user.user_id, movie.movie_id)
        app.library.ratings.rate(user.user_id, movie.movie_id, arguments.stars)
    change = f" (was {previous:g})" if previous not in (None, arguments.stars) else ""
    print(f"{user.name} rated {movie.label} {arguments.stars:g} stars{change}")
    return 0


def run_ratings(arguments: argparse.Namespace, settings: Settings) -> int:
    with create_application(settings) as app:
        user = find_user(app, arguments.user)
        catalog = app.recommendations.engine.catalog
        if arguments.export:
            arguments.export.write_text(
                app.library.export_ratings(user.user_id, catalog), "utf-8", newline=""
            )
            print(f"wrote {arguments.export}")
            return 0
        ratings = app.library.ratings.of_user(user.user_id)
        rows = [
            (
                f"{rating.stars:g}",
                catalog.get(rating.movie_id).label
                if rating.movie_id in catalog
                else f"id:{rating.movie_id} (not in this catalogue)",
                rating.rated_at.date(),
            )
            for rating in ratings[: arguments.count]
        ]
    print(output.table(("stars", "movie", "rated"), rows, right=(0,)))
    return 0


def run_import(arguments: argparse.Namespace, settings: Settings) -> int:
    try:
        content = arguments.file.read_bytes()
    except OSError as error:
        print(f"cannot read {arguments.file}: {error.strerror}", file=sys.stderr)
        return 2
    with create_application(settings) as app:
        user = find_user(app, arguments.user)
        summary = app.library.import_ratings(
            user.user_id,
            content,
            app.recommendations.engine.search.titles,
            arguments.service,
            arguments.overwrite,
        )
    unmatched = summary.result.unmatched
    print(f"imported {summary.stored} rating(s), {summary.already_rated} already present")
    if unmatched:
        print(f"{len(unmatched)} not in the catalogue, for example:")
        for rating in unmatched[:5]:
            print(f"  {rating.title}" + (f" ({rating.year})" if rating.year else ""))
    return 0


def run_watchlist(arguments: argparse.Namespace, settings: Settings) -> int:
    with create_application(settings) as app:
        user = find_user(app, arguments.user)
        if arguments.add is not None:
            movie = _movie(app, arguments.add)
            app.library.watchlist.add(user.user_id, movie.movie_id, arguments.note)
            print(f"added {movie.label}")
            return 0
        if arguments.remove is not None:
            movie = _movie(app, arguments.remove)
            if not app.library.watchlist.remove(user.user_id, movie.movie_id):
                print(f"{movie.label} was not on the list")
                return 1
            print(f"removed {movie.label}")
            return 0
        catalog = app.recommendations.engine.catalog
        rows = [
            (catalog.get(entry.movie_id).label, entry.added_at.date(), entry.note)
            for entry in app.library.watchlist.of_user(user.user_id)
            if entry.movie_id in catalog
        ]
    print(output.table(("movie", "added", "note"), rows))
    return 0


def run_taste(arguments: argparse.Namespace, settings: Settings) -> int:
    with create_application(settings) as app:
        user = find_user(app, arguments.user)
        profile = app.recommendations.taste(user.user_id)
    if not profile.rating_count:
        print(f"{user.name} has not rated anything yet")
        return 1
    print(f"{profile.rating_count} films, {profile.average:.2f} stars on average")
    if profile.minutes_watched:
        print(f"about {profile.minutes_watched // 60:,} hours of film")
    most = max(count for _, count in profile.histogram)
    print()
    for value, count in profile.histogram:
        print(f"{value:>4}  {output.bar(count / most, 30)} {count}")
    for heading, items in (
        ("Genres", profile.genres),
        ("Directors", profile.directors),
        ("Actors", profile.actors),
        ("Decades", profile.decades),
    ):
        if items:
            rows = [
                (item.name, item.count, item.average, f"{item.strength:+.2f}") for item in items
            ]
            print(f"\n{heading}")
            print(output.table(("name", "films", "stars", "vs. usual"), rows, right=(1, 2, 3)))
    if profile.contrarian_picks:
        print("\nWhere you disagree with everyone")
        rows = [(movie.label, f"{gap:+.1f}") for movie, gap in profile.contrarian_picks]
        print(output.table(("movie", "stars"), rows, right=(1,)))
    return 0
