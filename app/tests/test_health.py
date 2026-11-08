from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app


def test_health_returns_ok_with_versions():
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "app_version": __version__,
        "model_version": None,
        "model_registry_version": None,
        "model_loaded_at": None,
        "champion": None,
        "features": {"status": "not_configured", "bar_time": None, "age_seconds": None},
    }


def test_health_reports_loaded_model_version():
    application = create_app()
    application.state.model_version = "7"

    response = TestClient(application).get("/health")

    assert response.json()["model_version"] == "7"
