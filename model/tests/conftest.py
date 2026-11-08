import pytest


@pytest.fixture(autouse=True)
def no_mlflow_server(monkeypatch):
    """Training tests never log to a real MLflow server, even if one is configured locally."""
    for name in ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
