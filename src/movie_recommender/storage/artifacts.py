"""Versioned storage for built models.

Layout::

    artifacts/model/
        CURRENT                     name of the active build
        20260214T101500-3f9a1c/
            manifest.json           file checksums and build metadata
            catalog.jsonl.gz
            content.npz
            ...

A build is written to a temporary directory and renamed into place, then ``CURRENT`` is replaced
atomically. A running server therefore never sees a half-written model, and going back to an
earlier build only means pointing ``CURRENT`` at it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from movie_recommender.exceptions import (
    ArtifactCorruptError,
    ArtifactError,
    ArtifactNotFoundError,
)

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
MANIFEST = "manifest.json"
POINTER = "CURRENT"
_TEMPORARY_PREFIX = ".building-"


@dataclass(frozen=True, slots=True)
class Manifest:
    build_id: str
    created_at: str
    files: dict[str, str]
    metadata: dict[str, Any] = field(default_factory=dict)
    format_version: int = FORMAT_VERSION

    def to_json(self) -> str:
        document = {
            "format_version": self.format_version,
            "build_id": self.build_id,
            "created_at": self.created_at,
            "metadata": self.metadata,
            "files": self.files,
        }
        return json.dumps(document, indent=2, sort_keys=True) + "\n"

    @classmethod
    def read(cls, directory: Path) -> Manifest:
        path = directory / MANIFEST
        try:
            document = json.loads(path.read_text("utf-8"))
            manifest = cls(
                build_id=document["build_id"],
                created_at=document["created_at"],
                files=dict(document["files"]),
                metadata=dict(document["metadata"]),
                format_version=int(document["format_version"]),
            )
        except FileNotFoundError:
            raise ArtifactNotFoundError(f"{directory} has no manifest") from None
        except (ValueError, KeyError, TypeError) as error:
            raise ArtifactCorruptError(f"{path} is unreadable: {error}") from error
        if manifest.format_version != FORMAT_VERSION:
            raise ArtifactError(
                f"build {manifest.build_id} uses format {manifest.format_version}, this version "
                f"of the package reads format {FORMAT_VERSION}; rebuild the model"
            )
        return manifest


class Build:
    """Read access to one published build."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.manifest = Manifest.read(directory)

    def __contains__(self, name: str) -> bool:
        return name in self.manifest.files

    def path(self, name: str) -> Path:
        if name not in self.manifest.files:
            raise ArtifactNotFoundError(f"build {self.manifest.build_id} has no {name}")
        return self.directory / name

    def arrays(self, name: str) -> dict[str, np.ndarray]:
        """Load an ``.npz`` file. Pickled objects inside it are refused."""
        path = self.path(name)
        try:
            with np.load(path, allow_pickle=False) as archive:
                return {key: archive[key] for key in archive.files}
        except (OSError, ValueError, EOFError) as error:
            raise ArtifactCorruptError(f"cannot read {path}: {error}") from error

    def verify(self) -> None:
        """Compare every file with the checksum recorded when it was built."""
        damaged = [
            name
            for name, expected in self.manifest.files.items()
            if not (self.directory / name).is_file()
            or file_digest(self.directory / name) != expected
        ]
        if damaged:
            raise ArtifactCorruptError(
                f"build {self.manifest.build_id} has missing or altered files: "
                + ", ".join(sorted(damaged))
            )


class BuildWriter:
    """Collects the files of a build in progress."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.metadata: dict[str, Any] = {}

    def path(self, name: str) -> Path:
        return self.directory / name

    def write_arrays(self, name: str, arrays: Mapping[str, np.ndarray]) -> None:
        np.savez_compressed(self.path(name), **arrays)


class ArtifactStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    @contextmanager
    def new_build(self) -> Iterator[BuildWriter]:
        """Write a build; it is published only if the block finishes without an exception."""
        self.root.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix=_TEMPORARY_PREFIX, dir=self.root))
        writer = BuildWriter(directory)
        try:
            yield writer
            self._publish(writer)
        finally:
            shutil.rmtree(directory, ignore_errors=True)

    def _publish(self, writer: BuildWriter) -> None:
        files = {
            path.name: file_digest(path) for path in sorted(writer.directory.iterdir())
        }
        if not files:
            raise ArtifactError("refusing to publish a build with no files")
        now = datetime.now(UTC)
        content = hashlib.sha256("".join(files.values()).encode()).hexdigest()[:6]
        build_id = f"{now:%Y%m%dT%H%M%S}-{content}"
        manifest = Manifest(build_id, now.isoformat(timespec="seconds"), files, writer.metadata)
        writer.path(MANIFEST).write_text(manifest.to_json(), "utf-8")
        # mkdtemp creates private directories, but a server may run as a different user.
        writer.directory.chmod(0o755)
        writer.directory.rename(self.root / build_id)
        self.activate(build_id)
        logger.info("published build", extra={"build": build_id, "files": len(files)})

    def activate(self, build_id: str) -> None:
        """Make an existing build the current one."""
        if build_id not in self.build_ids():
            raise ArtifactNotFoundError(f"no build named {build_id} in {self.root}")
        temporary = self.root / f"{POINTER}.tmp"
        temporary.write_text(build_id + "\n", "utf-8")
        os.replace(temporary, self.root / POINTER)

    def build_ids(self) -> list[str]:
        """Published builds, newest first."""
        if not self.root.is_dir():
            return []
        found = [path.parent.name for path in self.root.glob(f"*/{MANIFEST}")]
        return sorted((n for n in found if not n.startswith(_TEMPORARY_PREFIX)), reverse=True)

    def current_id(self) -> str | None:
        try:
            return (self.root / POINTER).read_text("utf-8").strip() or None
        except FileNotFoundError:
            return None

    def current(self) -> Build:
        build_id = self.current_id()
        if build_id is None:
            raise ArtifactNotFoundError(
                f"no model has been built in {self.root}; run 'movie-recommender build' first"
            )
        return Build(self.root / build_id)

    def prune(self, keep: int = 3) -> list[str]:
        """Delete old builds, always sparing the current one. Returns what was removed."""
        if keep < 1:
            raise ValueError("at least one build must be kept")
        current = self.current_id()
        removed = [b for b in self.build_ids()[keep:] if b != current]
        for build_id in removed:
            shutil.rmtree(self.root / build_id)
        return removed


def file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
