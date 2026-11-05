"""Request and response models for the API."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class HealthResponse(BaseModel):
    status: str
    app_version: str
    model_version: str | None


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
