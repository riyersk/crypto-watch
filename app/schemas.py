"""Request and response models for the API."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class FeatureFreshness(BaseModel):
    status: Literal["fresh", "stale", "missing", "unavailable", "not_configured"]
    bar_time: datetime | None = Field(
        default=None, description="Close time of the newest hour in the stored window."
    )
    age_seconds: float | None = Field(default=None, description="Seconds since that hour closed.")
    store: Literal["ok", "missing", "unavailable", "not_configured"] | None = Field(
        default=None,
        description="How the last read from Redis went; the window above is kept in memory "
        "and served while it's fresh, even when Redis is unavailable.",
    )
    store_checked_seconds_ago: float | None = Field(
        default=None, description="Seconds since the API last read Redis."
    )


class ModelInfo(BaseModel):
    model_version: str
    model_registry_version: str | None = None
    loaded_at: datetime


class HealthResponse(BaseModel):
    status: str
    app_version: str = Field(description="Release the image was built as (e.g. v1.3.0).")
    app_commit: str = Field(default="unknown", description="Git commit the image was built from.")
    model_version: str | None
    model_registry_version: str | None = Field(
        default=None, description="Registered model and version (name/version), if loaded by alias."
    )
    model_loaded_at: datetime | None = None
    champion: ModelInfo | None = Field(
        default=None,
        description="Staging only: the production model, loaded alongside for the shadow test.",
    )
    features: FeatureFreshness


class ReloadResponse(BaseModel):
    status: Literal["reloaded", "unchanged"]
    model_version: str
    model_registry_version: str | None
    previous_model_version: str | None
    champion: ModelInfo | None = None
    champion_error: str | None = Field(
        default=None, description="Why the champion kept its previous model, if it did."
    )


class PredictRequest(BaseModel):
    features: list[list[FiniteFloat]] = Field(
        min_length=1,
        description=(
            "Hourly feature rows, oldest first. Each row holds the raw (unscaled) "
            "feature values in the model's feature column order."
        ),
    )


class PredictResponse(BaseModel):
    regime: Literal["bearish", "flat", "bullish"]
    probabilities: dict[str, float]
    model_version: str
    bar_time: datetime | None = Field(
        default=None,
        description=(
            "For live predictions: close time of the newest hour used. The regime is "
            "for the hours after it. Null when the window was posted."
        ),
    )
