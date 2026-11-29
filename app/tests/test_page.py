import fakeredis
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import follow
from app.follow import FollowState
from app.live import outcomes
from app.main import create_app
from app.predictions import PredictionLog, PredictionRecord
from app.shadow import ModelScore
from app.tests.test_live import BAR, NOW, window
from feature_store.online import RedisOnlineStore
from features.build import FEATURE_COLUMNS
from model.labels import REGIMES

RETURN_6H = FEATURE_COLUMNS.index("return_6h")


def test_the_page_is_served_at_the_root():
    response = TestClient(create_app()).get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "What Crypto Watch expects Bitcoin to do over the next 6 hours" in response.text
    assert 'id="history"' in response.text
    assert 'id="follow"' in response.text


def test_the_page_shows_the_release_and_model_version_from_health():
    client = TestClient(create_app())

    page = client.get("/").text
    health = client.get("/health").json()

    for field in ("app_version", "model_registry_version"):
        assert f"health.body?.{field}" in page, field
        assert field in health, field
    assert "Release ${release}" in page


def test_the_page_may_be_cached_briefly_and_the_api_not_at_all():
    client = TestClient(create_app())

    assert client.get("/").headers["cache-control"] == "public, max-age=60"
    for path in ("/health", "/predictions", "/follow", "/docs"):
        assert client.get(path).headers["cache-control"] == "no-store", path
    assert client.post("/predict").headers["cache-control"] == "no-store"


def test_no_history_where_predictions_arent_logged():
    body = TestClient(create_app()).get("/predictions").json()

    assert body == {"available": False, "hours": 48, "predictions": []}


def test_hours_must_be_reasonable():
    client = TestClient(create_app())

    assert client.get("/predictions?hours=0").status_code == 422
    assert client.get("/predictions?hours=1000").status_code == 422


def test_an_outcome_is_the_return_6h_six_hours_later():
    stored = window()

    known = outcomes(stored)

    hours = pd.date_range(end=BAR, periods=24, freq="h")
    assert known[hours[-1] - pd.Timedelta("6h")] == stored.values[-1, RETURN_6H]
    assert known[hours[0] - pd.Timedelta("6h")] == stored.values[0, RETURN_6H]
    assert BAR not in known  # its outcome is 6 hours in the future
    assert outcomes(None) == {}


def predicted(bar_time, regime):
    probs = {r: (0.8 if r == regime else 0.1) for r in REGIMES}
    return PredictionRecord(
        bar_time, bar_time, ModelScore("crypto-watch-regime/3", "sha", probs, 1.0)
    )


@pytest.fixture
def production(model_artifact, monkeypatch):
    monkeypatch.setenv("RECORD_PREDICTIONS", "true")
    server = fakeredis.FakeServer()
    store = RedisOnlineStore(fakeredis.FakeRedis(server=server))
    values = np.zeros((24, len(FEATURE_COLUMNS)))
    values[-5, RETURN_6H] = 0.015  # BAR-4h: +1.5% over the 6 hours since BAR-10h
    stored = window()
    store.write(type(stored)(stored.coin, BAR, stored.feature_columns, values, stored.written_at))
    log = PredictionLog(fakeredis.FakeRedis(server=server))
    for bar_time, regime in (
        (BAR - pd.Timedelta("60h"), "flat"),  # older than 48 hours
        (BAR - pd.Timedelta("10h"), "flat"),  # outcome known: bullish
        (BAR - pd.Timedelta("9h"), "flat"),  # outcome known: flat (0%)
        (BAR, "bearish"),  # outcome not known yet
    ):
        log.add("bitcoin", predicted(bar_time, regime))
    return TestClient(create_app(model_artifact, online_store=store, clock=lambda: NOW))


def test_history_with_outcomes_where_known(production):
    body = production.get("/predictions").json()

    assert body["available"] is True
    points = body["predictions"]
    assert [pd.Timestamp(p["bar_time"]) for p in points] == [
        BAR - pd.Timedelta("10h"),
        BAR - pd.Timedelta("9h"),
        BAR,
    ]
    assert [(p["regime"], p["outcome"]) for p in points] == [
        ("flat", "bullish"),
        ("flat", "flat"),
        ("bearish", None),
    ]
    assert points[0]["outcome_return"] == pytest.approx(0.015)
    assert points[0]["model_registry_version"] == "crypto-watch-regime/3"


def test_a_failed_hour_shows_its_error(production, model_artifact):
    log = PredictionLog(production.app.state.online_store.client)
    log.add(
        "bitcoin",
        PredictionRecord(
            BAR + pd.Timedelta("1h"), NOW, ModelScore("crypto-watch-regime/3", "sha", error="boom")
        ),
    )

    last = production.get("/predictions?hours=72").json()["predictions"][-1]

    assert (last["regime"], last["error"]) == (None, "boom")


def test_no_follow_total_where_predictions_arent_logged():
    body = TestClient(create_app()).get("/follow").json()

    assert body["available"] is False


def test_no_follow_total_before_the_ops_job_first_runs(production):
    assert production.get("/follow").json()["available"] is False


def test_the_follow_total_from_the_ops_job(production):
    client = production.app.state.online_store.client
    follow.write(client, "bitcoin", FollowState(BAR - pd.Timedelta("30h"), BAR, 1.023, True, 5, 3))

    body = production.get("/follow").json()

    assert body["available"] is True
    assert pd.Timestamp(body["start"]) == BAR - pd.Timedelta("30h")
    assert pd.Timestamp(body["through"]) == BAR
    assert body["change"] == pytest.approx(0.023)
    assert (body["holding"], body["checks"], body["trades"], body["fee"]) == (True, 5, 3, 0.001)
