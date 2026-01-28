"""Application settings.

Values are resolved in three layers, later ones winning: the defaults below, an optional
``movie-recommender.toml``, and ``MOVIEREC_<SECTION>_<FIELD>`` environment variables. Settings
objects are frozen; anything that needs a variation should use ``dataclasses.replace``.
"""

from __future__ import annotations

import dataclasses
import os
import tomllib
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from movie_recommender.exceptions import ConfigError

ENV_PREFIX = "MOVIEREC"
CONFIG_ENV_VAR = f"{ENV_PREFIX}_CONFIG"
DEFAULT_CONFIG_NAME = "movie-recommender.toml"

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


@dataclass(frozen=True, slots=True)
class PathSettings:
    """Where inputs are read from and outputs are written to."""

    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    cache_dir: Path = Path(".cache")
    database: Path = Path("artifacts/user-data.db")

    @property
    def movies_csv(self) -> Path:
        return self.data_dir / "tmdb_5000_movies.csv"

    @property
    def credits_csv(self) -> Path:
        return self.data_dir / "tmdb_5000_credits.csv"

    @property
    def ratings_csv(self) -> Path:
        return self.data_dir / "ratings.csv"

    @property
    def links_csv(self) -> Path:
        return self.data_dir / "links.csv"

    @property
    def legacy_pickle(self) -> Path:
        return self.artifacts_dir / "movie_dict.pkl"

    @property
    def model_dir(self) -> Path:
        return self.artifacts_dir / "model"


@dataclass(frozen=True, slots=True)
class FeatureSettings:
    """How movies become vectors."""

    max_features: int = 20_000
    min_document_frequency: int = 2
    top_cast: int = 4
    stem: bool = True
    genre_weight: int = 2
    keyword_weight: int = 2
    cast_weight: int = 1
    director_weight: int = 2

    def __post_init__(self) -> None:
        _require(self.max_features > 0, "features.max_features must be positive")
        _require(
            self.min_document_frequency >= 1, "features.min_document_frequency must be at least 1"
        )
        _require(self.top_cast >= 0, "features.top_cast cannot be negative")
        for name in ("genre_weight", "keyword_weight", "cast_weight", "director_weight"):
            _require(getattr(self, name) >= 0, f"features.{name} cannot be negative")


@dataclass(frozen=True, slots=True)
class ModelSettings:
    """Recommender hyperparameters."""

    neighbours: int = 50
    popularity_quantile: float = 0.7
    knn_shrinkage: float = 25.0
    factors: int = 32
    regularisation: float = 0.08
    epochs: int = 15
    seed: int = 7
    content_weight: float = 0.6
    collaborative_weight: float = 0.3
    popularity_weight: float = 0.1
    diversity: float = 0.2

    def __post_init__(self) -> None:
        _require(self.neighbours > 0, "model.neighbours must be positive")
        _require(0 <= self.popularity_quantile < 1, "model.popularity_quantile must be in [0, 1)")
        _require(self.knn_shrinkage >= 0, "model.knn_shrinkage cannot be negative")
        _require(self.factors > 0, "model.factors must be positive")
        _require(self.regularisation > 0, "model.regularisation must be positive")
        _require(self.epochs > 0, "model.epochs must be positive")
        _require(0 <= self.diversity <= 1, "model.diversity must be in [0, 1]")
        weights = (self.content_weight, self.collaborative_weight, self.popularity_weight)
        _require(min(weights) >= 0, "model blend weights cannot be negative")
        _require(sum(weights) > 0, "at least one model blend weight must be positive")


@dataclass(frozen=True, slots=True)
class TMDBSettings:
    """Access to the TMDB web API. Poster lookups are disabled when no key is configured."""

    api_key: str = field(default="", repr=False)
    base_url: str = "https://api.themoviedb.org/3"
    image_base_url: str = "https://image.tmdb.org/t/p"
    language: str = "en-US"
    timeout_seconds: float = 5.0
    max_retries: int = 3
    requests_per_second: float = 20.0
    cache_ttl_hours: float = 24.0 * 7

    def __post_init__(self) -> None:
        _require(self.timeout_seconds > 0, "tmdb.timeout_seconds must be positive")
        _require(self.max_retries >= 0, "tmdb.max_retries cannot be negative")
        _require(self.requests_per_second > 0, "tmdb.requests_per_second must be positive")
        _require(self.cache_ttl_hours >= 0, "tmdb.cache_ttl_hours cannot be negative")

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)


@dataclass(frozen=True, slots=True)
class ApiSettings:
    """HTTP server options."""

    host: str = "127.0.0.1"
    port: int = 8000
    max_page_size: int = 100
    cors_origins: tuple[str, ...] = ()
    requests_per_minute: int = 240

    def __post_init__(self) -> None:
        _require(0 < self.port < 65536, "api.port must be a valid TCP port")
        _require(self.max_page_size > 0, "api.max_page_size must be positive")
        _require(self.requests_per_minute >= 0, "api.requests_per_minute cannot be negative")


@dataclass(frozen=True, slots=True)
class LogSettings:
    level: str = "INFO"
    json: bool = False


@dataclass(frozen=True, slots=True)
class Settings:
    paths: PathSettings = field(default_factory=PathSettings)
    features: FeatureSettings = field(default_factory=FeatureSettings)
    model: ModelSettings = field(default_factory=ModelSettings)
    tmdb: TMDBSettings = field(default_factory=TMDBSettings)
    api: ApiSettings = field(default_factory=ApiSettings)
    log: LogSettings = field(default_factory=LogSettings)


def load_settings(
    path: Path | None = None, environ: Mapping[str, str] | None = None
) -> Settings:
    """Resolve settings from defaults, an optional TOML file and the environment.

    An explicitly named file must exist; the default file is used only when present.
    """
    env = os.environ if environ is None else environ
    explicit = path or (Path(env[CONFIG_ENV_VAR]) if env.get(CONFIG_ENV_VAR) else None)
    if explicit is not None:
        document = _read_toml(explicit)
    elif Path(DEFAULT_CONFIG_NAME).is_file():
        document = _read_toml(Path(DEFAULT_CONFIG_NAME))
    else:
        document = {}

    section_types = typing.get_type_hints(Settings)
    unknown = sorted(set(document) - set(section_types))
    if unknown:
        raise ConfigError(f"unknown configuration section(s): {', '.join(unknown)}")

    sections = {
        name: _build_section(name, cls, document.get(name, {}), env)
        for name, cls in section_types.items()
    }
    return Settings(**sections)


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except FileNotFoundError:
        raise ConfigError(f"configuration file not found: {path}") from None
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path} is not valid TOML: {error}") from error


def _build_section(name: str, cls: type, raw: Any, env: Mapping[str, str]) -> Any:
    if not isinstance(raw, dict):
        raise ConfigError(f"[{name}] must be a table")
    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ConfigError(f"unknown setting(s) in [{name}]: {', '.join(unknown)}")

    values = {key: _coerce(f"{name}.{key}", value, hints[key]) for key, value in raw.items()}
    for key in known:
        variable = f"{ENV_PREFIX}_{name}_{key}".upper()
        if variable in env:
            values[key] = _coerce(variable, env[variable], hints[key])
    if name == "tmdb" and not values.get("api_key") and env.get("TMDB_API_KEY"):
        values["api_key"] = env["TMDB_API_KEY"]
    return cls(**values)


def _coerce(label: str, value: Any, target: Any) -> Any:
    """Convert a TOML or environment value to the annotated type of a setting."""
    if typing.get_origin(target) in (typing.Union, types.UnionType):
        if value is None:
            return None
        target = next(arg for arg in typing.get_args(target) if arg is not type(None))
    try:
        if target is bool:
            return _coerce_bool(value)
        if target is Path:
            return Path(value).expanduser()
        if target in (int, float):
            if isinstance(value, bool):
                raise ValueError("expected a number")
            if target is int and isinstance(value, float) and not value.is_integer():
                raise ValueError("expected a whole number")
            return target(value)
        if typing.get_origin(target) is tuple:
            items = value.split(",") if isinstance(value, str) else value
            return tuple(str(item).strip() for item in items if str(item).strip())
        return str(value)
    except (TypeError, ValueError) as error:
        raise ConfigError(f"invalid value for {label}: {value!r} ({error})") from error


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    raise ValueError("expected true or false")
