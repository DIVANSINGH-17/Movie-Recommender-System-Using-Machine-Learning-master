"""Entry point of the ``movie-recommender`` command."""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from movie_recommender import __version__
from movie_recommender.cli import library, model, recommend
from movie_recommender.config import Settings, load_settings
from movie_recommender.exceptions import MovieRecommenderError
from movie_recommender.log import configure_logging


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="movie-recommender", description="Movie recommendations from the TMDB 5000 dataset."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", type=Path, help="path to a TOML settings file")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug messages")
    parser.add_argument("-q", "--quiet", action="store_true", help="show only errors")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    for module in (recommend, library, model):
        module.register(commands)

    serve = commands.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    serve.set_defaults(run=run_serve)
    return parser


def run_serve(arguments: argparse.Namespace, settings: Settings) -> int:
    try:
        import uvicorn

        from movie_recommender.api.app import create_api
    except ModuleNotFoundError as error:
        print(
            f"{error.name} is not installed; run: pip install 'movie-recommender[api]'",
            file=sys.stderr,
        )
        return 2
    changes = {
        name: value
        for name, value in (("host", arguments.host), ("port", arguments.port))
        if value is not None
    }
    api = dataclasses.replace(settings.api, **changes)
    settings = dataclasses.replace(settings, api=api)
    uvicorn.run(create_api(settings), host=api.host, port=api.port, log_config=None)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    arguments = create_parser().parse_args(argv)
    try:
        settings = load_settings(arguments.config)
        # Tables go to stdout, so informational logging would only be noise for most commands.
        level = "DEBUG" if arguments.verbose else "ERROR" if arguments.quiet else None
        if level is None and arguments.command not in ("build", "serve", "evaluate", "tune"):
            level = "WARNING"
        log = settings.log if level is None else dataclasses.replace(settings.log, level=level)
        configure_logging(log)
        return arguments.run(arguments, settings)
    except (MovieRecommenderError, ValueError) as error:
        if arguments.verbose:
            raise
        print(f"error: {error}", file=sys.stderr)
        return 1
    except BrokenPipeError:
        # The reader (such as ``head``) closed early. Point stdout elsewhere so that the
        # interpreter does not fail again while flushing it on exit.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
