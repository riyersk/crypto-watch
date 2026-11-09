import shutil

import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from app.main import create_app
from app.registry import RegistryClient
from app.tests.conftest import make_artifact
from app.tests.test_registry import BASE, FakeMlflow

TOKEN = "s3cret"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def reload_token(monkeypatch):
    monkeypatch.setenv("RELOAD_TOKEN", TOKEN)


@pytest.fixture
def mlflow_server(monkeypatch):
    server = FakeMlflow()
    monkeypatch.setenv("MODEL_URI", "models:/crypto-watch-regime@staging")
    return server


def registry_app(server):
    return create_app(registry=RegistryClient(BASE, "reader", "x", http=server))


def reloads(client, result: str) -> float:
    for line in client.get("/metrics").text.splitlines():
        if line.startswith(f'model_reloads_total{{result="{result}"}}'):
            return float(line.split()[-1])
    return 0.0


def test_reload_is_disabled_without_a_token(model_artifact):
    response = TestClient(create_app(model_artifact)).post("/reload")

    assert response.status_code == 503
    assert "RELOAD_TOKEN" in response.json()["detail"]


@pytest.mark.parametrize(
    "headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": TOKEN}]
)
def test_reload_needs_the_right_token(model_artifact, reload_token, headers):
    assert (
        TestClient(create_app(model_artifact)).post("/reload", headers=headers).status_code == 401
    )


def test_reload_picks_up_a_changed_file(tmp_path, reload_token):
    path = make_artifact(tmp_path / "live", seed=0)
    client = TestClient(create_app(path))
    first = client.get("/health").json()["model_version"]
    shutil.copy(make_artifact(tmp_path / "next", seed=1), path)

    response = client.post("/reload", headers=AUTH)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "reloaded"
    assert body["previous_model_version"] == first
    assert body["model_version"] != first
    assert client.get("/health").json()["model_version"] == body["model_version"]


def test_reload_without_changes_reports_unchanged(model_artifact, reload_token):
    client = TestClient(create_app(model_artifact))

    assert client.post("/reload", headers=AUTH).json()["status"] == "unchanged"
    assert reloads(client, "unchanged") == 1


def test_reload_loads_a_model_when_there_was_none(tmp_path, reload_token):
    path = tmp_path / "live" / "model.pt"
    client = TestClient(create_app(path))
    assert client.post("/predict", json={"features": [[0.0] * 7] * 4}).status_code == 503
    make_artifact(tmp_path / "live")

    body = client.post("/reload", headers=AUTH).json()

    assert body["status"] == "reloaded" and body["previous_model_version"] is None
    assert client.post("/predict", json={"features": [[0.0] * 7] * 4}).status_code == 200


def test_reload_follows_the_alias(tmp_path, mlflow_server, reload_token):
    mlflow_server.point("3", "run3", make_artifact(tmp_path / "v3", seed=3).read_bytes())
    client = TestClient(registry_app(mlflow_server))
    mlflow_server.point("4", "run4", make_artifact(tmp_path / "v4", seed=4).read_bytes())

    body = client.post("/reload", headers=AUTH).json()

    assert body["status"] == "reloaded"
    assert body["model_registry_version"] == "crypto-watch-regime/4"
    assert client.get("/health").json()["model_registry_version"] == "crypto-watch-regime/4"


def test_a_corrupt_model_is_rejected_and_the_current_one_keeps_serving(
    tmp_path, mlflow_server, reload_token
):
    mlflow_server.point("3", "run3", make_artifact(tmp_path / "v3", seed=3).read_bytes())
    client = TestClient(registry_app(mlflow_server))
    serving = client.get("/health").json()["model_version"]
    mlflow_server.point("4", "run4", b"not a model")

    response = client.post("/reload", headers=AUTH)

    assert response.status_code == 422
    assert f"still serving {serving}" in response.json()["detail"]
    assert client.get("/health").json()["model_version"] == serving
    assert reloads(client, "rejected") == 1


def test_a_model_with_nan_outputs_is_rejected(tmp_path, mlflow_server, reload_token):
    mlflow_server.point("3", "run3", make_artifact(tmp_path / "v3", seed=3).read_bytes())
    client = TestClient(registry_app(mlflow_server))
    nan_model = make_artifact(tmp_path / "v4", seed=4, nan_weights=True).read_bytes()
    mlflow_server.point("4", "run4", nan_model)

    response = client.post("/reload", headers=AUTH)

    assert response.status_code == 422
    assert "non-finite" in response.json()["detail"]


def test_a_full_disk_rejects_the_new_model_and_keeps_serving(
    tmp_path, mlflow_server, reload_token, monkeypatch
):
    mlflow_server.point("3", "run3", make_artifact(tmp_path / "v3", seed=3).read_bytes())
    client = TestClient(registry_app(mlflow_server))
    serving = client.get("/health").json()["model_registry_version"]
    mlflow_server.point("4", "run4", make_artifact(tmp_path / "v4", seed=4).read_bytes())
    # The new version can't be written to the cache (chaos scenario 11: disk full).
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("")
    monkeypatch.setenv("MODEL_CACHE_DIR", str(blocked))

    response = client.post("/reload", headers=AUTH)

    assert response.status_code == 422
    assert "still serving" in response.json()["detail"]
    assert client.get("/health").json()["model_registry_version"] == serving


def test_a_damaged_cached_copy_is_downloaded_again(tmp_path, mlflow_server, reload_token):
    mlflow_server.point("3", "run3", make_artifact(tmp_path / "v3", seed=3).read_bytes())
    client = TestClient(registry_app(mlflow_server))
    cached = next((tmp_path / "model-cache").rglob("model.pt"))
    cached.write_bytes(b"damaged")

    response = client.post("/reload", headers=AUTH)

    assert response.status_code == 200
    assert cached.read_bytes() != b"damaged"


def test_staging_loads_the_champion_alongside(tmp_path, mlflow_server, reload_token, monkeypatch):
    monkeypatch.setenv("CHAMPION_URI", "models:/crypto-watch-regime@production")
    mlflow_server.point("3", "run3", make_artifact(tmp_path / "v3", seed=3).read_bytes())
    client = TestClient(registry_app(mlflow_server))

    champion = client.get("/health").json()["champion"]

    assert champion["model_registry_version"] == "crypto-watch-regime/3"
    reload_body = client.post("/reload", headers=AUTH).json()
    assert reload_body["champion"]["model_registry_version"] == "crypto-watch-regime/3"
    assert reload_body["champion_error"] is None


def test_no_champion_outside_staging(model_artifact):
    assert TestClient(create_app(model_artifact)).get("/health").json()["champion"] is None


def samples(client, name: str) -> list:
    """The samples of one metric, parsed rather than matched as text."""
    text = client.get("/metrics").text
    return [
        sample
        for family in text_string_to_metric_families(text)
        for sample in family.samples
        if sample.name == name
    ]


def test_metrics_report_the_served_model(model_artifact):
    client = TestClient(create_app(model_artifact))
    version = client.get("/health").json()["model_version"]

    info = samples(client, "model_info")
    loaded = samples(client, "model_loaded_timestamp_seconds")

    assert [(s.labels, s.value) for s in info] == [
        ({"role": "serving", "version": version, "registry_version": ""}, 1.0)
    ]
    assert [s.labels for s in loaded] == [{"role": "serving"}]
