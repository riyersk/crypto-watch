"""FastAPI application entry point.

Run locally with: uv run uvicorn app.main:app --reload
The model is loaded from $MODEL_PATH (default: artifacts/model.pt) at startup.
"""

import logging
import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app import __version__
from app.metrics import HttpMetrics, instrument
from app.predictor import Predictor
from app.schemas import HealthResponse, PredictRequest, PredictResponse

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


async def validation_error_response(_: Request, exc: RequestValidationError) -> JSONResponse:
    """422 with each error's type, location and message, without echoing the input.

    FastAPI's default handler includes the rejected value, which can't be
    serialized when it's NaN or Infinity, turning a 422 into a 500.
    """
    detail = [{"type": e["type"], "loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


def create_app(model_path: Path | None = None) -> FastAPI:
    """Build the FastAPI application.

    A factory keeps tests isolated: each test gets a fresh app and state.
    """
    application = FastAPI(title="crypto-watch", version=__version__)
    application.add_exception_handler(RequestValidationError, validation_error_response)

    path = model_path or Path(os.environ.get(MODEL_PATH_ENV, DEFAULT_MODEL_PATH))
    predictor = load_predictor(path)
    application.state.predictor = predictor
    application.state.model_version = predictor.version if predictor else None

    metrics = HttpMetrics()
    application.state.metrics = metrics
    instrument(application, metrics)

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            app_version=__version__,
            model_version=application.state.model_version,
        )

    @application.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        loaded: Predictor | None = application.state.predictor
        if loaded is None:
            raise HTTPException(status_code=503, detail="No model loaded")
        try:
            window = np.asarray(request.features, dtype=np.float32)
            probabilities = loaded.predict_proba(window)
        except ValueError as err:  # wrong window shape, or rows of different lengths
            raise HTTPException(status_code=422, detail=str(err)) from err
        return PredictResponse(
            regime=max(probabilities, key=probabilities.__getitem__),
            probabilities=probabilities,
            model_version=loaded.version,
        )

    @application.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        return metrics.render()

    return application


app = create_app()
