"""Load the serving model from the MLflow registry by alias, over MLflow's REST API.

Set MODEL_URI to a registry alias, e.g. ``models:/crypto-watch-regime@production``.
At startup the service asks MLflow which version the alias points to and
downloads that version's ``model.pt`` through the server. Downloads are cached
by version under MODEL_CACHE_DIR; if MLflow can't be reached, the version the
alias pointed to last time is loaded from the cache.

Connection settings use MLflow's own variable names: MLFLOW_TRACKING_URI,
MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD. Plain REST keeps the
MLflow client and its dependencies out of the serving image.
"""

import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import requests

logger = logging.getLogger(__name__)

MODEL_URI_ENV = "MODEL_URI"
CACHE_DIR_ENV = "MODEL_CACHE_DIR"
TRACKING_URI_ENV = "MLFLOW_TRACKING_URI"
USERNAME_ENV = "MLFLOW_TRACKING_USERNAME"
PASSWORD_ENV = "MLFLOW_TRACKING_PASSWORD"
DEFAULT_CACHE_DIR = Path(tempfile.gettempdir()) / "crypto-watch-models"
MODEL_FILE = "model.pt"
ARTIFACT_SCHEME = "mlflow-artifacts:/"
TIMEOUT_SECONDS = 10

_MODEL_URI = re.compile(r"^models:/(?P<name>[^@/]+)@(?P<alias>[^@/]+)$")


class HttpGetter(Protocol):
    def get(self, url: str, **kwargs: Any) -> requests.Response: ...


class RegistryError(Exception):
    """The model couldn't be fetched from the registry or found in the cache."""


@dataclass(frozen=True)
class ModelRef:
    name: str
    alias: str

    @classmethod
    def parse(cls, uri: str) -> "ModelRef":
        match = _MODEL_URI.match(uri)
        if not match:
            raise ValueError(f"Expected models:/<name>@<alias>, got {uri!r}")
        return cls(match["name"], match["alias"])


@dataclass(frozen=True)
class FetchedModel:
    path: Path
    version: str
    from_cache: bool  # True when MLflow was unreachable and the cached version was used


class RegistryClient:
    """The two MLflow REST calls serving needs: resolve an alias, download a file."""

    def __init__(
        self,
        tracking_uri: str,
        username: str | None = None,
        password: str | None = None,
        http: HttpGetter | None = None,
    ) -> None:
        self.base = tracking_uri.rstrip("/")
        self.auth = (username, password) if username and password else None
        self.http = http or requests.Session()

    @classmethod
    def from_env(cls) -> "RegistryClient":
        uri = os.environ.get(TRACKING_URI_ENV)
        if not uri:
            raise RegistryError(f"{MODEL_URI_ENV} is set but {TRACKING_URI_ENV} is not")
        return cls(uri, os.environ.get(USERNAME_ENV), os.environ.get(PASSWORD_ENV))

    def _get(self, path: str, **params: str) -> requests.Response:
        response = self.http.get(
            f"{self.base}{path}", params=params or None, auth=self.auth, timeout=TIMEOUT_SECONDS
        )
        response.raise_for_status()
        return response

    def alias_version(self, ref: ModelRef) -> dict[str, Any]:
        """The model version the alias points to (with ``version`` and ``source``)."""
        response = self._get(
            "/api/2.0/mlflow/registered-models/alias", name=ref.name, alias=ref.alias
        )
        return response.json()["model_version"]

    def run(self, run_id: str) -> dict[str, Any]:
        """A run's info and data (params, tags, metrics), e.g. a version's training lineage."""
        return self._get("/api/2.0/mlflow/runs/get", run_id=run_id).json()["run"]

    def download(self, source: str, filename: str, destination: Path) -> None:
        """Download ``filename`` from a version's artifact folder, through the server."""
        if not source.startswith(ARTIFACT_SCHEME):
            raise RegistryError(f"Can only download {ARTIFACT_SCHEME} sources, got {source!r}")
        path = source.removeprefix(ARTIFACT_SCHEME).strip("/")
        response = self._get(f"/api/2.0/mlflow-artifacts/artifacts/{path}/{filename}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(destination.suffix + ".partial")
        partial.write_bytes(response.content)
        partial.replace(destination)  # never leave a half-written model in the cache


def _pointer(cache_dir: Path, ref: ModelRef) -> Path:
    """Records which version the alias pointed to at the last successful fetch."""
    return cache_dir / ref.name / f"{ref.alias}.json"


def fetch_model(ref: ModelRef, client: RegistryClient, cache_dir: Path) -> FetchedModel:
    """The model the alias points to now, or the cached one if MLflow is unreachable."""
    try:
        info = client.alias_version(ref)
        version = str(info["version"])
        path = cache_dir / ref.name / version / MODEL_FILE
        if not path.exists():
            client.download(info["source"], MODEL_FILE, path)
        _pointer(cache_dir, ref).write_text(json.dumps({"version": version}))
        return FetchedModel(path, version, from_cache=False)
    except (requests.RequestException, KeyError, ValueError, RegistryError) as err:
        pointer = _pointer(cache_dir, ref)
        if pointer.exists():
            version = json.loads(pointer.read_text())["version"]
            path = cache_dir / ref.name / version / MODEL_FILE
            if path.exists():
                logger.warning(
                    "Registry unavailable (%s); using cached %s version %s", err, ref.name, version
                )
                return FetchedModel(path, version, from_cache=True)
        message = f"Can't fetch {ref.name}@{ref.alias} and nothing is cached: {err}"
        raise RegistryError(message) from err


def cache_dir_from_env() -> Path:
    value = os.environ.get(CACHE_DIR_ENV)
    return Path(value) if value else DEFAULT_CACHE_DIR
