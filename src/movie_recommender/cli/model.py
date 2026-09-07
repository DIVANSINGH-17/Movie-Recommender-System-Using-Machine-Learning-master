"""Commands that build, inspect and evaluate models."""

from __future__ import annotations

import argparse
import functools
import sys
from collections.abc import Callable, Mapping

from movie_recommender.cli import output
from movie_recommender.cli.options import add_json, fraction, positive_int
from movie_recommender.config import Settings
from movie_recommender.data.loader import has_tmdb, load_tmdb
from movie_recommender.data.movielens import Interactions
from movie_recommender.data.quality import Severity, assess, malformed_cells
from movie_recommender.evaluation.metrics import paired_difference
from movie_recommender.evaluation.runner import EvaluationResult, Scorer, compare
from movie_recommender.evaluation.splits import Split, SplitStrategy, split
from movie_recommender.evaluation.tuning import tune_blend
from movie_recommender.exceptions import DataError
from movie_recommender.pipeline import (
    Source,
    build,
    fit_collaborative,
    fit_content,
    load_catalogue,
    load_interactions,
)
from movie_recommender.recommenders.factorization import FactorizationRecommender
from movie_recommender.recommenders.hybrid import Component, HybridRecommender
from movie_recommender.recommenders.item_knn import ItemKNNRecommender
from movie_recommender.recommenders.popularity import PopularityRecommender
from movie_recommender.storage.artifacts import ArtifactStore, Build
from movie_recommender.storage.database import Database
from movie_recommender.storage.events import EventRepository

RATINGS_NEEDED = "evaluation needs MovieLens ratings.csv and links.csv in the data directory"


def register(commands: argparse._SubParsersAction) -> None:
    builder = commands.add_parser("build", help="fit and publish the models")
    builder.add_argument("--source", type=Source, choices=list(Source), default=Source.AUTO)
    builder.add_argument("--keep", type=positive_int, default=3, help="builds to retain")
    builder.set_defaults(run=run_build)

    builds = commands.add_parser("builds", help="list, verify or switch builds")
    action = builds.add_mutually_exclusive_group()
    action.add_argument("--activate", metavar="BUILD", help="serve this build from now on")
    action.add_argument("--verify", action="store_true", help="check the current build's files")
    builds.set_defaults(run=run_builds)

    check = commands.add_parser("check-data", help="report on the quality of the source data")
    check.add_argument("--source", type=Source, choices=list(Source), default=Source.AUTO)
    check.add_argument("--strict", action="store_true", help="exit with 1 on any warning")
    check.set_defaults(run=run_check)

    evaluate = commands.add_parser("evaluate", help="compare models on held-out ratings")
    _add_split_options(evaluate)
    evaluate.add_argument("-k", type=positive_int, default=10, help="length of each list")
    add_json(evaluate)
    evaluate.set_defaults(run=run_evaluate)

    tune = commands.add_parser("tune", help="search for the best blend weights")
    _add_split_options(tune)
    tune.add_argument("-k", type=positive_int, default=10)
    tune.add_argument("--steps", type=positive_int, default=10, help="grid resolution")
    tune.set_defaults(run=run_tune)

    feedback = commands.add_parser("feedback", help="show how each build's picks were received")
    feedback.set_defaults(run=run_feedback)


def _add_split_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--split", type=SplitStrategy, choices=list(SplitStrategy), default=SplitStrategy.TEMPORAL
    )
    parser.add_argument("--test-share", type=fraction, default=0.2)
    parser.add_argument("--users", type=positive_int, default=500, help="most users to evaluate")
    parser.add_argument("--seed", type=int, default=0)


def run_build(arguments: argparse.Namespace, settings: Settings) -> int:
    build_id = build(settings, arguments.source, arguments.keep)
    manifest = ArtifactStore(settings.paths.model_dir).current().manifest
    print(f"built {build_id}")
    print(f"  movies  {manifest.metadata['movies']:,}")
    print(f"  ratings {manifest.metadata['ratings']:,}")
    print(f"  models  {', '.join(manifest.metadata['models'])}")
    return 0


def run_builds(arguments: argparse.Namespace, settings: Settings) -> int:
    store = ArtifactStore(settings.paths.model_dir)
    if arguments.activate:
        Build(store.root / arguments.activate).verify()
        store.activate(arguments.activate)
        print(f"now serving {arguments.activate}")
        return 0
    if arguments.verify:
        current = store.current()
        current.verify()
        print(f"{current.manifest.build_id} is intact")
        return 0
    active = store.current_id()
    rows = []
    for build_id in store.build_ids():
        manifest = Build(store.root / build_id).manifest
        rows.append(
            (
                "*" if build_id == active else "",
                build_id,
                manifest.metadata.get("source"),
                manifest.metadata.get("movies"),
                manifest.metadata.get("ratings"),
            )
        )
    print(output.table(("", "build", "source", "movies", "ratings"), rows, right=(3, 4)))
    return 0


def run_check(arguments: argparse.Namespace, settings: Settings) -> int:
    catalog, _, metadata = load_catalogue(settings, arguments.source)
    report = assess(catalog)
    print(f"{report.movie_count:,} movies from the {metadata['source']} dataset\n")
    print(
        output.table(
            ("field", "coverage", ""),
            [(item.field, f"{item.share:.1%}", output.bar(item.share)) for item in report.coverage],
            right=(1,),
        )
    )
    for reason, count in metadata.get("dropped_rows", {}).items():
        print(f"\ndropped {count} row(s): {reason}")
    if metadata["source"] == Source.TMDB and has_tmdb(settings.paths):
        for column, count in malformed_cells(load_tmdb(settings.paths)).items():
            if count:
                print(f"\n{count} unreadable cell(s) in {column}")
    print()
    for finding in report.findings:
        print(f"{finding.severity.name:<8} {finding.check}: {finding.message}")
        if finding.examples:
            print(f"{'':<8} e.g. {'; '.join(finding.examples)}")
    if report.worst is Severity.ERROR:
        return 1
    return int(arguments.strict and report.worst >= Severity.WARNING)


def _prepare(
    arguments: argparse.Namespace, settings: Settings
) -> tuple[Split, Callable[[Interactions], Mapping[str, Scorer]]]:
    """Load data, split it, and return a function fitting every model on a training set."""
    catalog, documents, _ = load_catalogue(settings)
    interactions = load_interactions(settings, catalog)
    if interactions is None:
        raise DataError(RATINGS_NEEDED)
    divided = split(interactions, arguments.split, arguments.test_share, arguments.seed)

    def fit(train: Interactions) -> Mapping[str, Scorer]:
        content = fit_content(documents, settings.features)
        popularity = PopularityRecommender.fit(catalog, settings.model.popularity_quantile)
        knn, factorization = fit_collaborative(train, settings.model)
        return {m.name: m for m in (content, popularity, knn, factorization)}

    return divided, fit


def _blend(models: Mapping[str, Scorer], settings: Settings) -> HybridRecommender:
    model = settings.model
    weights = {
        "content": model.content_weight,
        "popularity": model.popularity_weight,
        ItemKNNRecommender.name: model.collaborative_weight / 2,
        FactorizationRecommender.name: model.collaborative_weight / 2,
    }
    return HybridRecommender([Component(models[n], w) for n, w in weights.items()])


def run_evaluate(arguments: argparse.Namespace, settings: Settings) -> int:
    divided, fit = _prepare(arguments, settings)
    models = dict(fit(divided.train))
    models["hybrid"] = _blend(models, settings)
    builders = {
        name: functools.partial(lambda _train, model: model, model=model)
        for name, model in models.items()
    }
    results = compare(
        builders, divided, k=arguments.k, max_users=arguments.users, seed=arguments.seed
    )
    if arguments.json:
        output.print_json({result.model: result.summary() for result in results})
        return 0
    if not results[0].users:
        print("no user has a liked movie in the test set", file=sys.stderr)
        return 1
    columns = list(results[0].summary())
    rows = [(r.model, *(f"{value:.4f}" for value in r.summary().values())) for r in results]
    print(output.table(("model", *columns), rows, right=range(1, len(columns) + 1)))
    print(f"\n{len(results[0].users)} users, lists of {arguments.k}")
    _print_lead(results)
    return 0


def _print_lead(results: list[EvaluationResult]) -> None:
    """Say whether the best model's lead could be down to which users were sampled."""
    if len(results) < 2:
        return
    first, second = results[:2]
    gap = paired_difference(first.per_user["ndcg"], second.per_user["ndcg"])
    verdict = "a real difference" if gap.low > 0 else "too close to call"
    print(f"{first.model} leads {second.model} by {gap} NDCG: {verdict}")


def run_tune(arguments: argparse.Namespace, settings: Settings) -> int:
    divided, fit = _prepare(arguments, settings)
    result = tune_blend(
        list(fit(divided.train).values()),
        divided,
        steps=arguments.steps,
        k=arguments.k,
        max_users=arguments.users,
        seed=arguments.seed,
    )
    names = list(result.best.parameters)
    rows = [
        (*(f"{trial.parameters[name]:.2f}" for name in names), f"{trial.score:.4f}")
        for trial in result.trials[:10]
    ]
    print(output.table((*names, "ndcg"), rows, right=range(len(names) + 1)))
    print(f"\nbest blend scores {result.validation_score:.4f} on users it was not chosen on")
    weights = result.best.parameters
    collaborative = weights[ItemKNNRecommender.name] + weights[FactorizationRecommender.name]
    print("\n[model]")
    print(f"content_weight = {weights['content']:g}")
    print(f"collaborative_weight = {collaborative:g}")
    print(f"popularity_weight = {weights['popularity']:g}")
    return 0


def run_feedback(arguments: argparse.Namespace, settings: Settings) -> int:
    database = Database(settings.paths.database)
    try:
        performance = EventRepository(database).performance()
    finally:
        database.close()
    rows = [
        (p.build_id, p.shown, f"{p.open_rate:.1%}", f"{p.save_rate:.1%}", p.dismissed)
        for p in performance
    ]
    header = ("build", "shown", "opened", "saved", "dismissed")
    print(output.table(header, rows, right=(1, 2, 3, 4)))
    return 0
