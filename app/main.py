"""FastAPI application entry point.

Run locally with: uv run uvicorn app.main:app --reload
The model is loaded at startup from the MLflow registry if $MODEL_URI is set
(e.g. models:/crypto-watch-regime@production), otherwise from $MODEL_PATH
(default: artifacts/model.pt).
Live features come from the Redis online store at $REDIS_URL, if set.
"""

import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app import __version__
from app.live import (
    Freshness,
    LiveFeaturesError,
    check_freshness,
    coin_from_env,
    max_age_from_env,
    model_input,
    store_from_env,
)
from app.metrics import HttpMetrics, instrument
from app.predictor import Predictor
from app.registry import (
    MODEL_URI_ENV,
    ModelRef,
    RegistryClient,
    RegistryError,
    cache_dir_from_env,
    fetch_model,
)
from app.schemas import FeatureFreshness, HealthResponse, PredictRequest, PredictResponse
from feature_store.online import RedisOnlineStore

logger = logging.getLogger(__name__)

MODEL_PATH_ENV = "MODEL_PATH"
DEFAULT_MODEL_PATH = Path("artifacts/model.pt")


def load_predictor(path: Path) -> Predictor | None:
    """Load the model if the file exists; the API still starts without one."""
    if not path.exists():
        logger.warning("No model at %s; /predict will return 503 until one is loaded", path)
        return None
    predictor = Predictor.load(path)
    logger.info("Loaded model %s from %s", predictor.version, path)
    return predictor


def load_registry_model(
    uri: str, client: RegistryClient | None = None
) -> tuple[Predictor | None, str | None]:
    """Load the version a registry alias points to; returns the predictor and 'name/version'.

    Like a missing file, a failure leaves the API running without a model.
    """
    try:
        ref = ModelRef.parse(uri)
        fetched = fetch_model(ref, client or RegistryClient.from_env(), cache_dir_from_env())
    except (ValueError, RegistryError) as err:
        logger.error("Couldn't load %s (%s); /predict will return 503", uri, err)
        return None, None
    predictor = Predictor.load(fetched.path)
    source = "cache" if fetched.from_cache else "registry"
    logger.info("Loaded %s version %s (%s) from the %s", ref.name, fetched.version, uri, source)
    return predictor, f"{ref.name}/{fetched.version}"


async def validation_error_response(_: Request, exc: RequestValidationError) -> JSONResponse:
    """422 with each error's type, location and message, without echoing the input.

    FastAPI's default handler includes the rejected value, which can't be
    serialized when it's NaN or Infinity, turning a 422 into a 500.
    """
    detail = [{"type": e["type"], "loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def create_app(
    model_path: Path | None = None,
    online_store: RedisOnlineStore | None = None,
    clock: Callable[[], pd.Timestamp] = utc_now,
    registry: RegistryClient | None = None,
) -> FastAPI:
    """Build the FastAPI application.

    A factory keeps tests isolated: each test gets a fresh app and state.
    An explicit ``model_path`` wins; otherwise $MODEL_URI (registry) or
    $MODEL_PATH is used. Without ``online_store``, one is created from
    $REDIS_URL if it's set.
    """
    application = FastAPI(title="crypto-watch", version=__version__)
    application.add_exception_handler(RequestValidationError, validation_error_response)

    model_uri = os.environ.get(MODEL_URI_ENV)
    registry_version = None
    if model_path is None and model_uri:
        predictor, registry_version = load_registry_model(model_uri, registry)
    else:
        path = model_path or Path(os.environ.get(MODEL_PATH_ENV, DEFAULT_MODEL_PATH))
        predictor = load_predictor(path)
    application.state.predictor = predictor
    application.state.model_version = predictor.version if predictor else None
    application.state.model_registry_version = registry_version
    application.state.online_store = online_store if online_store is not None else store_from_env()
    application.state.coin = coin_from_env()
    application.state.max_feature_age = max_age_from_env()

    def freshness() -> Freshness:
        return check_freshness(
            application.state.online_store,
            application.state.coin,
            clock(),
            application.state.max_feature_age,
        )

    metrics = HttpMetrics()
    application.state.metrics = metrics
    instrument(application, metrics)

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        live = freshness()
        return HealthResponse(
            status="ok",
            app_version=__version__,
            model_version=application.state.model_version,
            model_registry_version=application.state.model_registry_version,
            features=FeatureFreshness(
                status=live.status,
                bar_time=live.window.bar_time if live.window else None,
                age_seconds=live.age.total_seconds() if live.age is not None else None,
            ),
        )

    @application.post("/predict", response_model=PredictResponse)
    def predict(request: Annotated[PredictRequest | None, Body()] = None) -> PredictResponse:
        """Predict from the latest live window, or from a posted window if one is sent."""
        loaded: Predictor | None = application.state.predictor
        if loaded is None:
            raise HTTPException(status_code=503, detail="No model loaded")

        bar_time = None
        if request is None:
            live = freshness()
            if live.status != "fresh":
                raise HTTPException(status_code=503, detail=live.reason)
            try:
                window = model_input(live.window, loaded)
            except LiveFeaturesError as err:
                raise HTTPException(status_code=503, detail=str(err)) from err
            bar_time = live.window.bar_time
        else:
            window = request.features

        try:
            probabilities = loaded.predict_proba(np.asarray(window, dtype=np.float32))
        except ValueError as err:  # wrong window shape, or rows of different lengths
            raise HTTPException(status_code=422, detail=str(err)) from err
        return PredictResponse(
            regime=max(probabilities, key=probabilities.__getitem__),
            probabilities=probabilities,
            model_version=loaded.version,
            bar_time=bar_time,
        )

    @application.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        return metrics.render()

    return application


app = create_app()
