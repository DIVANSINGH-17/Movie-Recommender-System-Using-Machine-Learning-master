"""Building models from source data and loading them back."""

from __future__ import annotations

import dataclasses
import enum
import logging
from dataclasses import dataclass
from typing import Any

from movie_recommender import __version__
from movie_recommender.catalog import MovieCatalog
from movie_recommender.config import FeatureSettings, ModelSettings, Settings
from movie_recommender.data.cleaning import clean_tmdb
from movie_recommender.data.legacy import load_legacy
from movie_recommender.data.loader import has_movielens, has_tmdb, load_movielens, load_tmdb
from movie_recommender.data.movielens import Interactions, build_interactions
from movie_recommender.exceptions import ArtifactCorruptError
from movie_recommender.features.tags import TagBuilder
from movie_recommender.log import timed
from movie_recommender.recommenders.base import Recommender
from movie_recommender.recommenders.content import ContentRecommender
from movie_recommender.recommenders.factorization import FactorizationRecommender
from movie_recommender.recommenders.hybrid import Component, Fusion, HybridRecommender
from movie_recommender.recommenders.item_knn import ItemKNNRecommender
from movie_recommender.recommenders.popularity import PopularityRecommender
from movie_recommender.storage.artifacts import ArtifactStore, Build

logger = logging.getLogger(__name__)

CATALOG_FILE = "catalog.jsonl.gz"
_MODEL_TYPES: dict[str, type[Recommender]] = {
    cls.name: cls
    for cls in (
        ContentRecommender,
        PopularityRecommender,
        ItemKNNRecommender,
        FactorizationRecommender,
    )
}


class Source(enum.StrEnum):
    """Which dataset to build the catalogue from."""

    AUTO = "auto"
    TMDB = "tmdb"
    LEGACY = "legacy"


@dataclass(frozen=True, slots=True)
class ModelBundle:
    """Everything needed to serve recommendations, with rows aligned across all parts."""

    build_id: str
    catalog: MovieCatalog
    content: ContentRecommender
    popularity: PopularityRecommender
    item_knn: ItemKNNRecommender | None
    factorization: FactorizationRecommender | None
    metadata: dict[str, Any]

    @property
    def collaborative(self) -> tuple[Recommender, ...]:
        return tuple(model for model in (self.item_knn, self.factorization) if model is not None)

    def hybrid(self, settings: ModelSettings, fusion: Fusion = Fusion.WEIGHTED) -> HybridRecommender:
        """Blend the available models.

        The collaborative weight is shared between the collaborative models present. Without any,
        the blend simply consists of the remaining components.
        """
        components = [
            Component(self.content, settings.content_weight),
            Component(self.popularity, settings.popularity_weight),
        ]
        partners = self.collaborative
        components += [
            Component(model, settings.collaborative_weight / len(partners)) for model in partners
        ]
        if not any(component.weight > 0 for component in components):
            # Only the collaborative weight was set, but this build has no collaborative model.
            components = [Component(self.content, 1.0)]
        return HybridRecommender(components, fusion)


def load_catalogue(
    settings: Settings, source: Source = Source.AUTO
) -> tuple[MovieCatalog, list[str], dict[str, Any]]:
    """Read movies and their documents. Returns the catalogue, documents and build metadata."""
    paths = settings.paths
    if source is Source.AUTO:
        source = Source.TMDB if has_tmdb(paths) else Source.LEGACY
        if source is Source.LEGACY:
            logger.warning(
                "TMDB CSV files not found, using the bundled dataset without genres or cast",
                extra={"data_dir": str(paths.data_dir)},
            )
    if source is Source.LEGACY:
        legacy = load_legacy(paths.legacy_pickle)
        return MovieCatalog(legacy.movies), legacy.documents, {"source": source.value}

    movies, report = clean_tmdb(load_tmdb(paths))
    documents = TagBuilder(settings.features).documents(movies)
    metadata = {"source": source.value, "dropped_rows": dict(report.dropped)}
    return MovieCatalog(movies), documents, metadata


def load_interactions(settings: Settings, catalog: MovieCatalog) -> Interactions | None:
    """MovieLens ratings mapped to the catalogue, or None when the files are absent."""
    if not has_movielens(settings.paths):
        return None
    return build_interactions(load_movielens(settings.paths), catalog)


def fit_content(documents: list[str], features: FeatureSettings) -> ContentRecommender:
    return ContentRecommender.fit(
        documents, features.max_features, features.min_document_frequency
    )


def fit_collaborative(
    interactions: Interactions, model: ModelSettings
) -> tuple[ItemKNNRecommender, FactorizationRecommender]:
    with timed(logger, "fitting item_knn"):
        knn = ItemKNNRecommender.fit(interactions, model.neighbours, model.knn_shrinkage)
    with timed(logger, "fitting factorization"):
        factorization = FactorizationRecommender.fit(
            interactions, model.factors, model.regularisation, model.epochs, model.seed
        )
    return knn, factorization


def build(settings: Settings, source: Source = Source.AUTO, keep_builds: int = 3) -> str:
    """Fit every model the available data allows, publish them, and return the build id."""
    with timed(logger, "loading catalogue") as details:
        catalog, documents, metadata = load_catalogue(settings, source)
        details["movies"] = len(catalog)

    models: list[Recommender] = []
    with timed(logger, "fitting content"):
        models.append(fit_content(documents, settings.features))
    models.append(PopularityRecommender.fit(catalog, settings.model.popularity_quantile))
    interactions = load_interactions(settings, catalog)
    if interactions is not None:
        models.extend(fit_collaborative(interactions, settings.model))

    store = ArtifactStore(settings.paths.model_dir)
    with store.new_build() as writer:
        catalog.save(writer.path(CATALOG_FILE))
        for model in models:
            writer.write_arrays(f"{model.name}.npz", model.state())
        writer.metadata.update(
            metadata,
            package_version=__version__,
            movies=len(catalog),
            ratings=len(interactions) if interactions is not None else 0,
            models=[model.name for model in models],
            features=dataclasses.asdict(settings.features),
            model=dataclasses.asdict(settings.model),
        )
    removed = store.prune(keep_builds)
    if removed:
        logger.info("removed old builds", extra={"count": len(removed)})
    return store.current().manifest.build_id


def load_bundle(source: ArtifactStore | Build, verify: bool = True) -> ModelBundle:
    """Load a build, checking that its files are intact and agree on the number of movies."""
    selected = source.current() if isinstance(source, ArtifactStore) else source
    if verify:
        selected.verify()
    catalog = MovieCatalog.load(selected.path(CATALOG_FILE))
    models: dict[str, Any] = {}
    for name, model_type in _MODEL_TYPES.items():
        filename = f"{name}.npz"
        if filename not in selected:
            continue
        try:
            models[name] = model_type.from_state(selected.arrays(filename))
        except KeyError as error:
            raise ArtifactCorruptError(f"{filename} is missing {error}") from error
    missing = {"content", "popularity"} - models.keys()
    if missing:
        raise ArtifactCorruptError(f"build lacks required model(s): {', '.join(sorted(missing))}")
    if models["content"].vectors.shape[0] != len(catalog):
        raise ArtifactCorruptError("content vectors and catalogue have different lengths")
    return ModelBundle(
        build_id=selected.manifest.build_id,
        catalog=catalog,
        content=models["content"],
        popularity=models["popularity"],
        item_knn=models.get("item_knn"),
        factorization=models.get("factorization"),
        metadata=selected.manifest.metadata,
    )
