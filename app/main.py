"""FastAPI application entry point.

Run locally with: uv run uvicorn app.main:app --reload
"""

from fastapi import FastAPI

from app import __version__
from app.schemas import HealthResponse


def create_app() -> FastAPI:
    """Build the FastAPI application.

    A factory keeps tests isolated: each test gets a fresh app and state.
    """
    application = FastAPI(title="crypto-watch", version=__version__)
    # Set when a model is loaded (issue #9); None until then.
    application.state.model_version = None

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            app_version=__version__,
            model_version=application.state.model_version,
        )

    return application


app = create_app()
