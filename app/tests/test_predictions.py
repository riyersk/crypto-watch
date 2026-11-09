import time

import fakeredis
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.live import check_freshness
from app.main import create_app
from app.metrics import HttpMetrics
from app.models import LoadedModel
from app.predictions import PredictionLog, PredictionRecord, PredictionRecorder
from app.predictor import Predictor
from app.shadow import ModelScore
from app.tests.conftest import FIXTURE_SEQ_LEN
from app.tests.test_live import BAR, NOW, window
from app.tests.test_shadow import metric
from feature_store.online import RedisOnlineStore
from model.labels import REGIMES

COIN = "bitcoin"
MAX_AGE = pd.Timedelta(minutes=75)


class Production:
    def __init__(self, server, model, now=NOW) -> None:
        self.online = RedisOnlineStore(fakeredis.FakeRedis(server=server))
        self.log = PredictionLog(fakeredis.FakeRedis(server=server))
        self.model = model
        self.now = now
        self.metrics = HttpMetrics()
        self.recorder = PredictionRecorder(
            self.log,
            COIN,
            lambda: check_freshness(self.online, COIN, self.now, MAX_AGE),
            lambda: self.model,
            lambda: self.now,
            self.metrics,
        )


@pytest.fixture
def server():
    return fakeredis.FakeServer()


@pytest.fixture
def loaded(model_artifact) -> LoadedModel:
    return LoadedModel(Predictor.load(model_artifact), "crypto-watch-regime/3", "x", NOW)


@pytest.fixture
def production(server, loaded):
    process = Production(server, loaded)
    process.online.write(window())
    return process


def record(bar_time: pd.Timestamp) -> PredictionRecord:
    score = ModelScore("crypto-watch-regime/3", "sha256:x", {r: 1 / 3 for r in REGIMES}, 1.0)
    return PredictionRecord(bar_time, bar_time + pd.Timedelta("1min"), score)


def test_records_the_served_models_prediction_for_the_hour(production, loaded):
    assert production.recorder.tick() == "recorded"

    [logged] = production.log.read(COIN)
    assert logged.bar_time == BAR
    assert logged.score.registry_version == "crypto-watch-regime/3"
    expected = loaded.predictor.predict_proba(window().values[-FIXTURE_SEQ_LEN:])
    assert logged.score.probabilities == pytest.approx(expected)
    assert metric(production.metrics, "prediction_log_records_total", result="recorded") == 1


def test_an_hour_is_recorded_once(production, server, loaded):
    other_slot = Production(server, loaded)

    assert production.recorder.tick() == "recorded"
    assert production.recorder.tick() == "already_recorded"
    assert other_slot.recorder.tick() == "already_recorded"
    # Redis itself refuses the duplicate when two writers race past the early check.
    assert production.log.add(COIN, record(BAR)) == "already_recorded"
    assert len(production.log.read(COIN)) == 1


def test_entries_past_retention_are_dropped(server):
    log = PredictionLog(fakeredis.FakeRedis(server=server))
    old, recent, newest = BAR - pd.Timedelta(days=20), BAR - pd.Timedelta(days=13), BAR

    for bar_time in (old, recent, newest):
        assert log.add(COIN, record(bar_time)) == "recorded"

    assert [r.bar_time for r in log.read(COIN)] == [recent, newest]
    assert [r.bar_time for r in log.read(COIN, since=BAR)] == [newest]


def test_nothing_is_recorded_without_a_model(production):
    production.model = None

    assert production.recorder.tick() == "no_model"
    assert production.log.read(COIN) == []


def test_stale_features_are_not_recorded(production):
    production.now = NOW + pd.Timedelta("2h")

    assert production.recorder.tick() == "no_features"
    assert production.log.read(COIN) == []


def test_redis_errors_are_counted_not_raised(production):
    down = fakeredis.FakeServer()
    down.connected = False
    production.recorder.log = PredictionLog(fakeredis.FakeRedis(server=down))

    assert production.recorder.tick() == "error"
    assert metric(production.metrics, "prediction_log_records_total", result="error") == 1


def test_records_round_trip_through_json():
    original = record(BAR)
    assert PredictionRecord.from_json(original.to_json()) == original


# ---- App wiring ----


def test_production_records_in_the_background(model_artifact, server, monkeypatch):
    monkeypatch.setenv("RECORD_PREDICTIONS", "true")
    online = RedisOnlineStore(fakeredis.FakeRedis(server=server))
    online.write(window())
    application = create_app(model_artifact, online_store=online, clock=lambda: NOW)
    application.state.prediction_loop.interval = 0.05
    log = PredictionLog(fakeredis.FakeRedis(server=server))

    with TestClient(application):
        deadline = time.monotonic() + 5
        while not log.read(COIN) and time.monotonic() < deadline:
            time.sleep(0.05)

    assert [r.bar_time for r in log.read(COIN)] == [BAR]
    assert application.state.shadow_loop is None  # no champion: not staging


def test_no_prediction_log_unless_switched_on(model_artifact, server):
    online = RedisOnlineStore(fakeredis.FakeRedis(server=server))

    application = create_app(model_artifact, online_store=online)

    assert application.state.prediction_log is None
    assert application.state.prediction_loop is None
