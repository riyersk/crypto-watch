"""Request and response models for the API."""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    app_version: str
    model_version: str | None
