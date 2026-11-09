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
        "app_commit": "unknown",
        "model_version": None,
        "model_registry_version": None,
        "model_loaded_at": None,
        "champion": None,
        "features": {
            "status": "not_configured",
            "bar_time": None,
            "age_seconds": None,
            "store": "not_configured",
            "store_checked_seconds_ago": None,
        },
    }


def test_health_reports_loaded_model_version():
    application = create_app()
    application.state.model_version = "7"

    response = TestClient(application).get("/health")

    assert response.json()["model_version"] == "7"


def test_health_reports_the_release_and_commit_from_the_image(monkeypatch):
    monkeypatch.setenv("APP_VERSION", "v1.3.0")
    monkeypatch.setenv("APP_COMMIT", "abc123")

    body = TestClient(create_app()).get("/health").json()

    assert (body["app_version"], body["app_commit"]) == ("v1.3.0", "abc123")
