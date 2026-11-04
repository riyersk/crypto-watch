"""FastAPI application entry point.

Run locally with: uv run uvicorn app.main:app --reload
"""

from fastapi import FastAPI, Response

from app import __version__
from app.metrics import HttpMetrics, instrument
from app.schemas import HealthResponse


def create_app() -> FastAPI:
    """Build the FastAPI application.

    A factory keeps tests isolated: each test gets a fresh app and state.
    """
    application = FastAPI(title="crypto-watch", version=__version__)
    # Set when a model is loaded (issue #9); None until then.
    application.state.model_version = None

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

    @application.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        return metrics.render()

    return application


app = create_app()
