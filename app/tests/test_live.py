import fakeredis
import numpy as np
import pandas as pd
import pytest
import redis
from fastapi.testclient import TestClient

from app import live
from app.main import create_app
from app.tests.conftest import FIXTURE_SEQ_LEN
from feature_store.online import OnlineWindow, RedisOnlineStore
from features.build import FEATURE_COLUMNS
from model.labels import REGIMES

BAR = pd.Timestamp("2026-11-06T14:00Z")
NOW = BAR + pd.Timedelta("5min")


def window(bar_time=BAR, hours: int = 24, columns=tuple(FEATURE_COLUMNS)) -> OnlineWindow:
    rng = np.random.default_rng(0)
    return OnlineWindow(
        coin="bitcoin",
        bar_time=bar_time,
        feature_columns=columns,
        values=rng.normal(size=(hours, len(columns))),
        written_at=bar_time + pd.Timedelta("3min"),
    )


def make_client(model_artifact, stored: OnlineWindow | None = None, now=NOW, store=None):
    store = store or RedisOnlineStore(fakeredis.FakeRedis())
    if stored is not None:
        store.write(stored)
    application = create_app(model_artifact, online_store=store, clock=lambda: now)
    return TestClient(application), application


def test_predict_without_a_body_uses_the_live_window(model_artifact):
    stored = window()
    client, application = make_client(model_artifact, stored)

    response = client.post("/predict")

    assert response.status_code == 200
    data = response.json()
    assert data["regime"] in REGIMES
    assert pd.Timestamp(data["bar_time"]) == BAR
    # Same answer as posting the newest seq_len rows of the stored window.
    expected = application.state.predictor.predict_proba(stored.values[-FIXTURE_SEQ_LEN:])
    assert data["probabilities"] == pytest.approx(expected)


def test_posted_window_still_works_and_has_no_bar_time(model_artifact):
    client, _ = make_client(model_artifact, window())

    response = client.post("/predict", json={"features": [[0.0] * 7] * FIXTURE_SEQ_LEN})

    assert response.status_code == 200
    assert response.json()["bar_time"] is None


def test_stale_features_return_503_with_the_reason(model_artifact):
    client, _ = make_client(model_artifact, window(), now=BAR + pd.Timedelta("3h"))

    response = client.post("/predict")

    assert response.status_code == 503
    assert "stale" in response.json()["detail"]
    assert "180 minutes ago" in response.json()["detail"]


def test_features_up_to_the_max_age_are_fresh(model_artifact):
    client, _ = make_client(model_artifact, window(), now=BAR + live.DEFAULT_MAX_AGE)

    assert client.post("/predict").status_code == 200


def test_missing_features_return_503(model_artifact):
    client, _ = make_client(model_artifact)

    response = client.post("/predict")

    assert response.status_code == 503
    assert response.json()["detail"] == "No live features stored yet"


def test_without_an_online_store_live_predict_returns_503(model_artifact):
    client = TestClient(create_app(model_artifact))

    response = client.post("/predict")

    assert response.status_code == 503
    assert "REDIS_URL" in response.json()["detail"]


def test_unreachable_redis_returns_503(model_artifact):
    class DownRedis(fakeredis.FakeRedis):
        def get(self, *args, **kwargs):
            raise redis.ConnectionError("connection refused")

    client, _ = make_client(model_artifact, store=RedisOnlineStore(DownRedis()))

    response = client.post("/predict")

    assert response.status_code == 503
    assert response.json()["detail"] == "Online feature store is unavailable"
    assert client.get("/health").json()["features"]["status"] == "unavailable"


def test_mismatched_feature_columns_return_503(model_artifact):
    columns = tuple(reversed(FEATURE_COLUMNS))
    client, _ = make_client(model_artifact, window(columns=columns))

    response = client.post("/predict")

    assert response.status_code == 503
    assert "feature columns" in response.json()["detail"]


def test_window_shorter_than_the_model_needs_returns_503(model_artifact):
    client, _ = make_client(model_artifact, window(hours=FIXTURE_SEQ_LEN - 1))

    response = client.post("/predict")

    assert response.status_code == 503
    assert f"needs {FIXTURE_SEQ_LEN}" in response.json()["detail"]


def test_live_predict_without_a_model_returns_503(tmp_path):
    client, _ = make_client(tmp_path / "missing.pt", window())

    assert client.post("/predict").status_code == 503


def test_health_reports_feature_freshness(model_artifact):
    client, _ = make_client(model_artifact, window(), now=BAR + pd.Timedelta("10min"))

    features = client.get("/health").json()["features"]

    assert features["status"] == "fresh"
    assert pd.Timestamp(features["bar_time"]) == BAR
    assert features["age_seconds"] == 600


def test_health_reports_stale_features(model_artifact):
    client, _ = make_client(model_artifact, window(), now=BAR + pd.Timedelta("2h"))

    assert client.get("/health").json()["features"]["status"] == "stale"


def test_settings_come_from_the_environment(monkeypatch):
    monkeypatch.setenv(live.COIN_ENV, "ethereum")
    monkeypatch.setenv(live.MAX_AGE_ENV, "90")
    monkeypatch.setenv(live.REDIS_URL_ENV, "redis://localhost:6379/0")

    assert live.coin_from_env() == "ethereum"
    assert live.max_age_from_env() == pd.Timedelta(minutes=90)
    assert isinstance(live.store_from_env(), RedisOnlineStore)
