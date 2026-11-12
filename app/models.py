"""The models the service holds, and loading them safely (at startup and on /reload).

A model is only installed after it loads and passes a sanity check, so a bad
artifact (corrupt file, NaN weights) is rejected while the current model keeps
serving.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from app.predictor import Predictor
from app.registry import (
    ModelRef,
    RegistryClient,
    RegistryError,
    cache_dir_from_env,
    fetch_model,
)
from model.labels import REGIMES

logger = logging.getLogger(__name__)

SANITY_WINDOWS = 8


class ModelLoadError(Exception):
    """The model couldn't be fetched, loaded, or failed its sanity check."""


@dataclass(frozen=True)
class LoadedModel:
    predictor: Predictor
    registry_version: str | None  # "name/version" when loaded by registry alias
    source: str  # the alias URI or file path it came from
    loaded_at: pd.Timestamp


def sanity_check(predictor: Predictor, n: int = SANITY_WINDOWS) -> None:
    """Score windows around the training data's average; outputs must be valid probabilities."""
    mean = np.asarray(predictor.scaler.mean)
    std = np.asarray(predictor.scaler.std)
    rng = np.random.default_rng(0)
    windows = (mean + rng.normal(size=(n, *predictor.input_shape)) * std).astype(np.float32)
    probabilities = predictor.predict_proba_batch(windows)
    if probabilities.shape != (n, len(REGIMES)):
        raise ModelLoadError(f"Model returned shape {probabilities.shape}")
    if not np.isfinite(probabilities).all():
        raise ModelLoadError("Model returned non-finite probabilities")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-4):
        raise ModelLoadError("Model probabilities don't sum to 1")


def _load_checked(path: Path) -> Predictor:
    try:
        predictor = Predictor.load(path)
    except Exception as err:  # torch raises many types for a damaged file
        raise ModelLoadError(f"Can't load {path.name}: {err}") from err
    sanity_check(predictor)
    return predictor


class ModelSource:
    """Where a model comes from: a registry alias (cached by version) or a file."""

    def __init__(
        self,
        uri: str | None = None,
        path: Path | None = None,
        registry: Callable[[], RegistryClient] | None = None,
        clock: Callable[[], pd.Timestamp] = lambda: pd.Timestamp.now(tz="UTC"),
    ) -> None:
        if (uri is None) == (path is None):
            raise ValueError("Give exactly one of uri or path")
        self.uri = uri
        self.path = path
        self.registry = registry or RegistryClient.from_env
        self.clock = clock

    @property
    def description(self) -> str:
        return self.uri or str(self.path)

    def current_version(self) -> str | None:
        """The registry version (``name/version``) the alias points to now, without loading it.

        None for a file, or if the registry can't be asked (the caller keeps
        what it has).
        """
        if self.uri is None:
            return None
        try:
            ref = ModelRef.parse(self.uri)
            info = self.registry().alias_version(ref)
            return f"{ref.name}/{info['version']}"
        except (ValueError, KeyError, RegistryError, requests.RequestException) as err:
            logger.warning("Can't resolve %s: %s", self.uri, err)
            return None

    def load(self) -> LoadedModel:
        """Fetch, load and check the model; raises ModelLoadError rather than return a bad one."""
        if self.path is not None:
            if not self.path.exists():
                raise ModelLoadError(f"No model at {self.path}")
            return LoadedModel(_load_checked(self.path), None, str(self.path), self.clock())

        try:
            ref = ModelRef.parse(self.uri)
            client = self.registry()
            fetched = fetch_model(ref, client, cache_dir_from_env())
        except (ValueError, RegistryError, OSError) as err:
            # OSError: the cache can't be written (e.g. a full disk). The
            # current model keeps serving rather than /reload failing with 500.
            raise ModelLoadError(str(err)) from err

        try:
            predictor = _load_checked(fetched.path)
        except ModelLoadError as err:
            # A damaged cached copy shouldn't block the version forever: drop it
            # and download once more (fails again if MLflow is unreachable).
            logger.warning("%s; removing the cached copy and fetching again", err)
            fetched.path.unlink(missing_ok=True)
            try:
                fetched = fetch_model(ref, client, cache_dir_from_env())
            except (RegistryError, OSError) as fetch_err:
                raise ModelLoadError(f"{err}; refetch failed: {fetch_err}") from fetch_err
            predictor = _load_checked(fetched.path)

        source = "cache" if fetched.from_cache else "registry"
        logger.info("Loaded %s version %s from the %s", ref.name, fetched.version, source)
        return LoadedModel(predictor, f"{ref.name}/{fetched.version}", self.uri, self.clock())
