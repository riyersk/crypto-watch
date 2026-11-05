import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.tests.conftest import FIXTURE_SEQ_LEN
from features.build import FEATURE_COLUMNS
from model.labels import REGIMES

ROW = [0.01, 0.02, 0.015, 55.0, 0.001, 0.0008, 0.3]  # one value per feature column


def body(rows: int = FIXTURE_SEQ_LEN, row: list[float] = ROW) -> dict:
    return {"features": [row] * rows}


def test_row_fixture_matches_feature_count():
    assert len(ROW) == len(FEATURE_COLUMNS)


def test_predict_returns_regime_and_probabilities(model_artifact):
    application = create_app(model_artifact)
    client = TestClient(application)

    response = client.post("/predict", json=body())

    assert response.status_code == 200
    data = response.json()
    assert data["regime"] in REGIMES
    assert set(data["probabilities"]) == set(REGIMES)
    assert sum(data["probabilities"].values()) == pytest.approx(1.0)
    assert data["regime"] == max(data["probabilities"], key=data["probabilities"].get)
    assert data["model_version"] == application.state.predictor.version


def test_health_reports_the_loaded_model(model_artifact):
    application = create_app(model_artifact)

    health = TestClient(application).get("/health").json()

    assert health["model_version"] == application.state.predictor.version


def test_wrong_number_of_rows_is_rejected(model_artifact):
    response = TestClient(create_app(model_artifact)).post("/predict", json=body(rows=2))

    assert response.status_code == 422
    assert f"Expected {FIXTURE_SEQ_LEN} rows" in response.json()["detail"]


def test_rows_of_different_lengths_are_rejected(model_artifact):
    ragged = {"features": [ROW] * (FIXTURE_SEQ_LEN - 1) + [ROW[:-1]]}

    response = TestClient(create_app(model_artifact)).post("/predict", json=ragged)

    assert response.status_code == 422


def test_non_finite_values_are_rejected(model_artifact):
    row = ", ".join(["NaN"] + ["0.0"] * (len(ROW) - 1))
    raw_body = '{"features": [' + ", ".join([f"[{row}]"] * FIXTURE_SEQ_LEN) + "]}"

    response = TestClient(create_app(model_artifact)).post(
        "/predict", content=raw_body, headers={"content-type": "application/json"}
    )

    assert response.status_code == 422
    errors = response.json()["detail"]
    assert errors[0]["type"] == "finite_number"
    assert "input" not in errors[0]  # rejected values aren't echoed back


def test_predict_without_a_model_returns_503(tmp_path):
    client = TestClient(create_app(tmp_path / "missing.pt"))

    response = client.post("/predict", json=body())

    assert response.status_code == 503
    assert client.get("/health").json()["model_version"] is None
