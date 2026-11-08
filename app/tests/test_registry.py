import json

import pytest
import requests
from fastapi.testclient import TestClient

from app.main import create_app
from app.registry import (
    ModelRef,
    RegistryClient,
    RegistryError,
    fetch_model,
)

BASE = "http://mlflow.test:5000"
ALIAS_URL = f"{BASE}/api/2.0/mlflow/registered-models/alias"
REF = ModelRef("crypto-watch-regime", "production")


def source(run: str) -> str:
    return f"mlflow-artifacts:/1/{run}/artifacts/model"


def artifact_url(run: str) -> str:
    return f"{BASE}/api/2.0/mlflow-artifacts/artifacts/1/{run}/artifacts/model/model.pt"


class Response:
    def __init__(self, status: int = 200, payload=None, content: bytes = b"") -> None:
        self.status_code = status
        self.payload = payload
        self.content = content

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self.payload


class FakeMlflow:
    """Serves one alias and some model files; ``down`` makes every request fail."""

    def __init__(self) -> None:
        self.version: tuple[str, str] | None = None  # (version, run id) the alias points to
        self.files: dict[str, bytes] = {}
        self.down = False
        self.calls: list[tuple[str, dict]] = []

    def point(self, version: str, run: str, content: bytes) -> None:
        self.version = (version, run)
        self.files[artifact_url(run)] = content

    def get(self, url: str, **kwargs) -> Response:
        self.calls.append((url, kwargs))
        if self.down:
            raise requests.ConnectionError("connection refused")
        if url == ALIAS_URL:
            if self.version is None:
                return Response(404, {"error_code": "RESOURCE_DOES_NOT_EXIST"})
            version, run = self.version
            return Response(200, {"model_version": {"version": version, "source": source(run)}})
        if url in self.files:
            return Response(200, content=self.files[url])
        return Response(404)

    def downloads(self) -> int:
        return sum(1 for url, _ in self.calls if url != ALIAS_URL)


@pytest.fixture
def mlflow_server():
    return FakeMlflow()


@pytest.fixture
def client(mlflow_server):
    return RegistryClient(BASE, "reader", "secret", http=mlflow_server)


def test_model_uri_is_parsed():
    assert ModelRef.parse("models:/crypto-watch-regime@staging") == ModelRef(
        "crypto-watch-regime", "staging"
    )


@pytest.mark.parametrize("uri", ["models:/name/3", "runs:/abc/model", "models:/name@"])
def test_other_uris_are_rejected(uri):
    with pytest.raises(ValueError, match="models:/<name>@<alias>"):
        ModelRef.parse(uri)


def test_fetch_downloads_the_aliased_version_with_credentials(mlflow_server, client, tmp_path):
    mlflow_server.point("3", "run3", b"model three")

    fetched = fetch_model(REF, client, tmp_path)

    assert fetched.version == "3" and not fetched.from_cache
    assert fetched.path.read_bytes() == b"model three"
    assert all(kwargs["auth"] == ("reader", "secret") for _, kwargs in mlflow_server.calls)
    assert all(kwargs["timeout"] for _, kwargs in mlflow_server.calls)


def test_a_cached_version_is_not_downloaded_again(mlflow_server, client, tmp_path):
    mlflow_server.point("3", "run3", b"model three")
    fetch_model(REF, client, tmp_path)

    fetch_model(REF, client, tmp_path)

    assert mlflow_server.downloads() == 1


def test_moving_the_alias_loads_the_new_version(mlflow_server, client, tmp_path):
    mlflow_server.point("3", "run3", b"model three")
    fetch_model(REF, client, tmp_path)
    mlflow_server.point("4", "run4", b"model four")

    fetched = fetch_model(REF, client, tmp_path)

    assert fetched.version == "4"
    assert fetched.path.read_bytes() == b"model four"


def test_registry_down_uses_the_last_fetched_version(mlflow_server, client, tmp_path):
    mlflow_server.point("3", "run3", b"model three")
    fetch_model(REF, client, tmp_path)
    mlflow_server.down = True

    fetched = fetch_model(REF, client, tmp_path)

    assert fetched.from_cache and fetched.version == "3"
    assert fetched.path.read_bytes() == b"model three"


def test_registry_down_with_nothing_cached_is_an_error(mlflow_server, client, tmp_path):
    mlflow_server.down = True

    with pytest.raises(RegistryError, match="nothing is cached"):
        fetch_model(REF, client, tmp_path)


def test_missing_alias_is_an_error(client, tmp_path):
    with pytest.raises(RegistryError):
        fetch_model(REF, client, tmp_path)


def test_failed_download_leaves_no_file_behind(mlflow_server, client, tmp_path):
    mlflow_server.point("3", "run3", b"model three")
    mlflow_server.files.clear()  # alias resolves, but the file is missing

    with pytest.raises(RegistryError):
        fetch_model(REF, client, tmp_path)

    assert not list(tmp_path.rglob("model.pt*"))


def test_only_proxied_artifact_sources_are_downloaded(client, tmp_path):
    with pytest.raises(RegistryError, match="mlflow-artifacts"):
        client.download("s3://bucket/model", "model.pt", tmp_path / "model.pt")


def test_client_from_env_needs_a_tracking_uri(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    with pytest.raises(RegistryError, match="MLFLOW_TRACKING_URI"):
        RegistryClient.from_env()


def test_client_from_env_reads_credentials(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", BASE + "/")
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "reader")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "secret")

    registry = RegistryClient.from_env()

    assert registry.base == BASE and registry.auth == ("reader", "secret")


def test_app_loads_the_model_by_alias(mlflow_server, client, model_artifact, monkeypatch):
    mlflow_server.point("7", "run7", model_artifact.read_bytes())
    monkeypatch.setenv("MODEL_URI", "models:/crypto-watch-regime@production")

    application = create_app(registry=client)
    health = TestClient(application).get("/health").json()

    assert health["model_registry_version"] == "crypto-watch-regime/7"
    assert health["model_version"].startswith("sha256:")


def test_app_starts_without_a_model_when_the_registry_fails(mlflow_server, client, monkeypatch):
    mlflow_server.down = True
    monkeypatch.setenv("MODEL_URI", "models:/crypto-watch-regime@production")

    test_client = TestClient(create_app(registry=client))

    assert test_client.get("/health").json()["model_version"] is None
    assert test_client.post("/predict", json={"features": [[0.0] * 7] * 4}).status_code == 503


def test_bad_model_uri_starts_without_a_model(monkeypatch):
    monkeypatch.setenv("MODEL_URI", "runs:/abc/model")

    assert TestClient(create_app()).get("/health").json()["model_version"] is None


def test_explicit_model_path_wins_over_model_uri(model_artifact, monkeypatch):
    monkeypatch.setenv("MODEL_URI", "models:/crypto-watch-regime@production")

    health = TestClient(create_app(model_artifact)).get("/health").json()

    assert health["model_version"] is not None
    assert health["model_registry_version"] is None


def test_pointer_records_the_last_version(mlflow_server, client, tmp_path):
    mlflow_server.point("3", "run3", b"x")

    fetch_model(REF, client, tmp_path)

    pointer = tmp_path / "crypto-watch-regime" / "production.json"
    assert json.loads(pointer.read_text()) == {"version": "3"}
