"""FastAPI application entry point.

Run locally with: uv run uvicorn app.main:app --reload
The model is loaded at startup from the MLflow registry if $MODEL_URI is set
(e.g. models:/crypto-watch-regime@production), otherwise from $MODEL_PATH
(default: artifacts/model.pt). POST /reload (with $RELOAD_TOKEN) loads it again,
e.g. after the alias moved. On staging, $CHAMPION_URI loads the production
model alongside, and app/shadow.py records both models' predictions for each
live hour (the shadow test).
Live features come from the Redis online store at $REDIS_URL, if set.
"""

import hmac
import logging
import os
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import redis
from fastapi import Body, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse

from app import commit, follow, release
from app.live import (
    Freshness,
    LiveFeaturesError,
    WindowCache,
    coin_from_env,
    max_age_from_env,
    model_input,
    outcomes,
    refresh_from_env,
    store_from_env,
)
from app.metrics import HttpMetrics, instrument
from app.models import LoadedModel, ModelLoadError, ModelSource
from app.predictions import PredictionLog, PredictionRecorder, enabled_from_env
from app.predictor import Predictor
from app.registry import MODEL_URI_ENV, RegistryClient
from app.schemas import (
    FeatureFreshness,
    FollowResponse,
    HealthResponse,
    ModelInfo,
    PredictionPoint,
    PredictionsResponse,
    PredictRequest,
    PredictResponse,
    ReloadResponse,
)
from app.shadow import ShadowLoop, ShadowRecorder, ShadowStore, interval_from_env
from feature_store.online import RedisOnlineStore
from model.labels import REGIMES, LabelConfig, regime_from_return

logger = logging.getLogger(__name__)

PAGE = Path(__file__).parent / "static" / "index.html"

MODEL_PATH_ENV = "MODEL_PATH"
DEFAULT_MODEL_PATH = Path("artifacts/model.pt")
CHAMPION_URI_ENV = "CHAMPION_URI"
RELOAD_TOKEN_ENV = "RELOAD_TOKEN"


def try_load(source: ModelSource, role: str) -> LoadedModel | None:
    """Load at startup; a failure leaves the API running without that model."""
    try:
        return source.load()
    except ModelLoadError as err:
        logger.error("No %s model from %s (%s)", role, source.description, err)
        return None


def model_info(loaded: LoadedModel | None) -> ModelInfo | None:
    if loaded is None:
        return None
    return ModelInfo(
        model_version=loaded.predictor.version,
        model_registry_version=loaded.registry_version,
        loaded_at=loaded.loaded_at,
    )


async def validation_error_response(_: Request, exc: RequestValidationError) -> JSONResponse:
    """422 with each error's type, location and message, without echoing the input.

    FastAPI's default handler includes the rejected value, which can't be
    serialized when it's NaN or Infinity, turning a 422 into a 500.
    """
    detail = [{"type": e["type"], "loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


def regime_name(ret: float, threshold: float) -> str:
    """The regime a 6-hour return falls in, with the training labels' thresholds."""
    return REGIMES[int(regime_from_return(pd.Series([ret]), threshold).iloc[0])]


def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Run the background loops while the server is up.

    The window cache everywhere; the shadow test on staging, the prediction log
    on production.
    """
    loops: list[ShadowLoop] = [
        loop
        for loop in (
            application.state.window_loop,
            application.state.shadow_loop,
            application.state.prediction_loop,
        )
        if loop is not None
    ]
    for loop in loops:
        loop.start()
    try:
        yield
    finally:
        for loop in loops:
            loop.stop()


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
    application = FastAPI(title="crypto-watch", version=release(), lifespan=lifespan)
    application.add_exception_handler(RequestValidationError, validation_error_response)

    @application.middleware("http")
    async def no_caching_unless_said(request: Request, call_next):
        """Responses aren't cached unless a route says otherwise.

        The public entry point is CloudFront, whose Free plan only has default
        caching rules: without a Cache-Control header it may keep a response
        for hours, and forecasts change every hour (docs/ops/cloudfront.md).
        """
        response = await call_next(request)
        response.headers.setdefault("Cache-Control", "no-store")
        return response

    model_uri = os.environ.get(MODEL_URI_ENV)
    registry_factory = (lambda: registry) if registry is not None else None
    if model_path is None and model_uri:
        source = ModelSource(uri=model_uri, registry=registry_factory, clock=clock)
    else:
        path = model_path or Path(os.environ.get(MODEL_PATH_ENV, DEFAULT_MODEL_PATH))
        source = ModelSource(path=path, clock=clock)
    champion_uri = os.environ.get(CHAMPION_URI_ENV)
    champion_source = (
        ModelSource(uri=champion_uri, registry=registry_factory, clock=clock)
        if champion_uri
        else None
    )
    application.state.reload_token = os.environ.get(RELOAD_TOKEN_ENV)
    reload_lock = threading.Lock()

    metrics = HttpMetrics()
    application.state.metrics = metrics
    metrics.app_info.labels(release(), commit()).set(1)
    instrument(application, metrics)

    def install(loaded: LoadedModel | None) -> None:
        """Swap in a model. Requests read the predictor once, so each finishes on one model."""
        application.state.model = loaded
        application.state.predictor = loaded.predictor if loaded else None
        application.state.model_version = loaded.predictor.version if loaded else None
        application.state.model_registry_version = loaded.registry_version if loaded else None
        if loaded:
            metrics.set_model(
                "serving", loaded.predictor.version, loaded.registry_version, loaded.loaded_at
            )

    def install_champion(loaded: LoadedModel | None) -> None:
        application.state.champion = loaded
        if loaded:
            metrics.set_model(
                "champion", loaded.predictor.version, loaded.registry_version, loaded.loaded_at
            )

    install(try_load(source, "serving"))
    install_champion(try_load(champion_source, "champion") if champion_source else None)
    application.state.online_store = online_store if online_store is not None else store_from_env()
    application.state.coin = coin_from_env()
    application.state.max_feature_age = max_age_from_env()

    window_cache = WindowCache(
        application.state.online_store, application.state.coin, refresh_from_env()
    )
    application.state.window_cache = window_cache
    application.state.window_loop = (
        ShadowLoop(window_cache, window_cache.refresh_seconds, name="window-cache")
        if application.state.online_store is not None and window_cache.refresh_seconds > 0
        else None
    )

    def freshness() -> Freshness:
        return window_cache.freshness(clock(), application.state.max_feature_age)

    def follow_production() -> None:
        """Keep staging's champion on the version production serves now.

        The production alias can move while a candidate is in its shadow test
        (a promotion, or one by hand), and staging only resolves it when it
        reloads. Checked before each new hour is recorded; if the registry
        can't be asked, the current champion stays.
        """
        current = application.state.champion
        latest = champion_source.current_version()
        if latest is None or (current is not None and current.registry_version == latest):
            return
        if not reload_lock.acquire(timeout=30):
            return  # a /reload is running; it reloads the champion too
        try:
            try:
                loaded = champion_source.load()
            except ModelLoadError as err:
                logger.warning("Production moved to %s, but loading it failed: %s", latest, err)
                return
            install_champion(loaded)
        finally:
            reload_lock.release()
        previous = current.registry_version if current else "none"
        logger.info("Champion: %s -> %s (production moved)", previous, loaded.registry_version)

    # The shadow test needs a champion to compare with, so it runs on staging only.
    application.state.shadow = None
    application.state.shadow_loop = None
    if champion_source is not None and application.state.online_store is not None:
        application.state.shadow = ShadowRecorder(
            ShadowStore(application.state.online_store.client),
            application.state.coin,
            freshness,
            lambda: (application.state.model, application.state.champion),
            clock,
            metrics,
            follow_champion=follow_production,
        )
        application.state.shadow_loop = ShadowLoop(application.state.shadow, interval_from_env())

    # Production records the served model's prediction for each hour (RECORD_PREDICTIONS).
    application.state.prediction_log = None
    application.state.prediction_loop = None
    if enabled_from_env() and application.state.online_store is not None:
        application.state.prediction_log = PredictionRecorder(
            PredictionLog(application.state.online_store.client),
            application.state.coin,
            freshness,
            lambda: application.state.model,
            clock,
            metrics,
        )
        application.state.prediction_loop = ShadowLoop(
            application.state.prediction_log, interval_from_env(), name="prediction-log"
        )

    @application.get(
        "/health",
        response_model=HealthResponse,
        responses={503: {"model": HealthResponse, "description": "No model is loaded"}},
    )
    def health(response: Response) -> HealthResponse:
        """The service's state. 503 when no model is loaded: the container is up but
        can't predict, so Docker marks it unhealthy and a deploy won't send it traffic.
        Stale features don't make it unready: they come from Redis, not this container."""
        live = freshness()
        ready = application.state.predictor is not None
        if not ready:
            response.status_code = 503
        return HealthResponse(
            status="ok" if ready else "no_model",
            app_version=release(),
            app_commit=commit(),
            model_version=application.state.model_version,
            model_registry_version=application.state.model_registry_version,
            model_loaded_at=application.state.model.loaded_at if application.state.model else None,
            champion=model_info(application.state.champion),
            features=FeatureFreshness(
                status=live.status,
                bar_time=live.window.bar_time if live.window else None,
                age_seconds=live.age.total_seconds() if live.age is not None else None,
                store=window_cache.store_status,
                store_checked_seconds_ago=window_cache.checked_seconds_ago(),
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

    @application.post("/reload", response_model=ReloadResponse)
    def reload(authorization: Annotated[str | None, Header()] = None) -> ReloadResponse:
        """Load the model again (e.g. after its alias moved) without restarting.

        The new model must load and pass a sanity check before it replaces the
        current one; otherwise the current model keeps serving (422).
        """
        token = application.state.reload_token
        if not token:
            raise HTTPException(
                status_code=503, detail=f"Reload is disabled (set {RELOAD_TOKEN_ENV})"
            )
        if not hmac.compare_digest(authorization or "", f"Bearer {token}"):
            raise HTTPException(status_code=401, detail="Missing or wrong reload token")

        with reload_lock:
            previous = application.state.model_version
            try:
                loaded = source.load()
            except ModelLoadError as err:
                metrics.reloads.labels("rejected").inc()
                kept = previous or "no model"
                raise HTTPException(
                    status_code=422, detail=f"Rejected the new model, still serving {kept}: {err}"
                ) from err
            install(loaded)
            result = "unchanged" if loaded.predictor.version == previous else "reloaded"
            metrics.reloads.labels(result).inc()

            champion_error = None
            if champion_source is not None:
                try:
                    install_champion(champion_source.load())
                except ModelLoadError as err:
                    champion_error = str(err)

        logger.info("Reload: %s, serving %s", result, loaded.predictor.version)
        return ReloadResponse(
            status=result,
            model_version=loaded.predictor.version,
            model_registry_version=loaded.registry_version,
            previous_model_version=previous,
            champion=model_info(application.state.champion),
            champion_error=champion_error,
        )

    @application.get("/", include_in_schema=False)
    def page() -> HTMLResponse:
        """The prediction page: the current regime and recent predictions (app/static)."""
        # The page itself only changes with a release; its data comes from the API.
        return HTMLResponse(PAGE.read_text(), headers={"Cache-Control": "public, max-age=60"})

    @application.get("/predictions", response_model=PredictionsResponse)
    def predictions(
        hours: Annotated[int, Query(ge=1, le=336, description="How far back")] = 48,
    ) -> PredictionsResponse:
        """Logged predictions for the last ``hours``, with what happened where it's known."""
        recorder = application.state.prediction_log
        if recorder is None:
            return PredictionsResponse(available=False, hours=hours)
        records = recorder.log.read(
            application.state.coin, since=clock() - pd.Timedelta(hours=hours)
        )
        actual = outcomes(freshness().window)
        threshold = LabelConfig().threshold
        points = []
        for record in records:
            probabilities = record.score.probabilities
            ret = actual.get(record.bar_time)
            points.append(
                PredictionPoint(
                    bar_time=record.bar_time,
                    regime=max(probabilities, key=probabilities.get) if probabilities else None,
                    probabilities=probabilities,
                    model_registry_version=record.score.registry_version,
                    outcome=None if ret is None else regime_name(ret, threshold),
                    outcome_return=ret,
                    error=record.score.error,
                )
            )
        return PredictionsResponse(available=True, hours=hours, predictions=points)

    @application.get("/follow", response_model=FollowResponse)
    def follow_total() -> FollowResponse:
        """The running return of following Crypto Watch since the first production prediction."""
        recorder = application.state.prediction_log
        if recorder is None:
            return FollowResponse(available=False)
        try:
            state = follow.read(recorder.log.client, application.state.coin)
        except redis.RedisError as err:
            raise HTTPException(503, "The online store can't be reached") from err
        if state is None:
            return FollowResponse(available=False)
        return FollowResponse(
            available=True,
            start=state.start,
            through=state.through,
            change=state.change,
            holding=state.holding,
            checks=state.checks,
            trades=state.trades,
            fee=state.fee,
        )

    @application.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        live = freshness()
        age = live.age.total_seconds() if live.age is not None else None
        metrics.set_features(live.status, age)
        metrics.online_store_up.set(1 if window_cache.store_status in ("ok", "missing") else 0)
        return metrics.render()

    return application


app = create_app()
