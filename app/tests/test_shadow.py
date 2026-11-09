import json
import time

import fakeredis
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from app.live import check_freshness
from app.main import create_app
from app.metrics import HttpMetrics
from app.models import LoadedModel
from app.predictor import Predictor
from app.registry import RegistryClient
from app.shadow import ModelScore, ShadowRecord, ShadowRecorder, ShadowStore
from app.tests.conftest import FIXTURE_SEQ_LEN, make_artifact
from app.tests.test_live import BAR, NOW, window
from app.tests.test_registry import BASE, FakeMlflow
from feature_store.online import RedisOnlineStore
from model.labels import REGIMES

COIN = "bitcoin"
MAX_AGE = pd.Timedelta(minutes=75)


def loaded(tmp_path, seed: int, version: int | None) -> LoadedModel:
    path = make_artifact(tmp_path / f"model-{seed}", seed=seed)
    registry_version = None if version is None else f"crypto-watch-regime/{version}"
    return LoadedModel(Predictor.load(path), registry_version, str(path), NOW)


class BrokenPredictor:
    """Loads fine but fails to score, as a model with an incompatible input would."""

    version = "sha256:broken"
    feature_columns = list(window().feature_columns)
    seq_len = FIXTURE_SEQ_LEN

    def predict_proba(self, _):
        raise RuntimeError("scoring failed")


class Staging:
    """A staging process: its models, the clock and a recorder sharing one Redis."""

    def __init__(self, server, challenger, champion, now=NOW) -> None:
        self.online = RedisOnlineStore(fakeredis.FakeRedis(server=server))
        self.store = ShadowStore(fakeredis.FakeRedis(server=server))
        self.challenger = challenger
        self.champion = champion
        self.now = now
        self.metrics = HttpMetrics()
        self.recorder = ShadowRecorder(
            self.store,
            COIN,
            lambda: check_freshness(self.online, COIN, self.now, MAX_AGE),
            lambda: (self.challenger, self.champion),
            lambda: self.now,
            self.metrics,
        )

    def records(self, challenger: str = "crypto-watch-regime/7") -> list[ShadowRecord]:
        return self.store.read(COIN, challenger)


def metric(metrics: HttpMetrics, name: str, **labels) -> float:
    text = metrics.render().body.decode()
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name == name and sample.labels == labels:
                return sample.value
    return 0.0


@pytest.fixture
def server():
    return fakeredis.FakeServer()


@pytest.fixture
def staging(server, tmp_path):
    process = Staging(server, loaded(tmp_path, 1, 7), loaded(tmp_path, 2, 3))
    process.online.write(window())
    return process


def test_both_models_score_the_same_live_hour(staging):
    assert staging.recorder.tick() == "recorded"

    [record] = staging.records()
    assert record.bar_time == BAR
    assert record.recorded_at == NOW
    newest = window().values[-FIXTURE_SEQ_LEN:]
    pairs = ((record.challenger, staging.challenger), (record.champion, staging.champion))
    for score, model in pairs:
        assert score.error is None
        assert score.registry_version == model.registry_version
        assert score.model_version == model.predictor.version
        assert set(score.probabilities) == set(REGIMES)
        assert score.probabilities == pytest.approx(model.predictor.predict_proba(newest))
        assert score.latency_ms >= 0
    assert record.challenger.probabilities != record.champion.probabilities
    assert staging.store.series(COIN) == {"crypto-watch-regime/7": BAR}


def test_an_hour_is_recorded_once_by_any_number_of_processes(staging, server):
    other_slot = Staging(server, staging.challenger, staging.champion)

    assert staging.recorder.tick() == "recorded"
    assert staging.recorder.tick() == "already_recorded"
    assert other_slot.recorder.tick() == "already_recorded"
    # The check inside the write's transaction catches a race the early check missed.
    assert staging.store.add(COIN, staging.records()[0]) == "already_recorded"
    assert len(staging.records()) == 1


def test_each_new_hour_is_appended(staging):
    staging.recorder.tick()
    staging.online.write(window(bar_time=BAR + pd.Timedelta("1h")))
    staging.now = NOW + pd.Timedelta("1h")

    assert staging.recorder.tick() == "recorded"
    assert [r.bar_time for r in staging.records()] == [BAR, BAR + pd.Timedelta("1h")]


def test_a_new_challenger_starts_its_own_series(staging, tmp_path):
    staging.recorder.tick()
    staging.challenger = loaded(tmp_path, 4, 8)

    assert staging.recorder.tick() == "recorded"
    assert len(staging.records("crypto-watch-regime/7")) == 1
    assert len(staging.records("crypto-watch-regime/8")) == 1
    assert staging.store.series(COIN) == {
        "crypto-watch-regime/7": BAR,
        "crypto-watch-regime/8": BAR,
    }


def test_stale_or_missing_features_are_not_recorded(server, staging):
    staging.now = NOW + pd.Timedelta("2h")
    assert staging.recorder.tick() == "no_features"

    empty = Staging(fakeredis.FakeServer(), staging.challenger, staging.champion)
    assert empty.recorder.tick() == "no_features"
    assert staging.records() == []


def test_a_challenger_not_from_the_registry_is_not_recorded(staging, tmp_path):
    staging.challenger = loaded(tmp_path, 1, None)
    assert staging.recorder.tick() == "no_challenger"
    staging.challenger = None
    assert staging.recorder.tick() == "no_challenger"


def test_a_missing_champion_is_recorded_as_an_error(staging):
    staging.champion = None

    assert staging.recorder.tick() == "recorded"
    [record] = staging.records()
    assert record.challenger.error is None
    assert record.champion.error == "No model loaded"
    assert record.champion.probabilities is None
    assert metric(staging.metrics, "shadow_model_errors_total", role="champion") == 1


def test_a_model_that_fails_to_score_is_recorded_as_an_error(staging):
    staging.challenger = LoadedModel(BrokenPredictor(), "crypto-watch-regime/7", "x", NOW)

    assert staging.recorder.tick() == "recorded"
    [record] = staging.records()
    assert record.challenger.error == "scoring failed"
    assert record.champion.error is None
    assert metric(staging.metrics, "shadow_model_errors_total", role="challenger") == 1


def test_a_decided_challenger_is_deleted_and_stays_deleted(staging):
    staging.recorder.tick()

    staging.store.decide(COIN, "crypto-watch-regime/7")

    assert staging.records() == []
    assert staging.store.series(COIN) == {}
    # A process still holding the decided challenger (e.g. the backup slot) can't recreate it.
    staging.online.write(window(bar_time=BAR + pd.Timedelta("1h")))
    staging.now = NOW + pd.Timedelta("1h")
    assert staging.recorder.tick() == "decided"
    score = ModelScore("crypto-watch-regime/7", "sha256:x", {r: 1 / 3 for r in REGIMES}, 1.0)
    late = ShadowRecord(BAR + pd.Timedelta("2h"), NOW, score, score)
    assert staging.store.add(COIN, late) == "decided"
    assert staging.records() == []
    assert staging.store.series(COIN) == {}


def test_redis_errors_are_counted_not_raised(staging):
    down = fakeredis.FakeServer()
    down.connected = False
    staging.recorder.store = ShadowStore(fakeredis.FakeRedis(server=down))

    assert staging.recorder.tick() == "error"
    assert metric(staging.metrics, "shadow_records_total", result="error") == 1


def test_records_round_trip_through_json(staging):
    staging.recorder.tick()
    [record] = staging.records()

    assert ShadowRecord.from_json(record.to_json()) == record


# The app wiring: staging (with a champion) runs the shadow test, production doesn't.


@pytest.fixture
def staging_app(tmp_path, monkeypatch, server):
    monkeypatch.setenv("MODEL_URI", "models:/crypto-watch-regime@staging")
    monkeypatch.setenv("CHAMPION_URI", "models:/crypto-watch-regime@production")
    mlflow = FakeMlflow()
    mlflow.point("7", "run7", make_artifact(tmp_path / "v7", seed=7).read_bytes())
    online = RedisOnlineStore(fakeredis.FakeRedis(server=server))
    online.write(window())
    return create_app(
        online_store=online,
        clock=lambda: NOW,
        registry=RegistryClient(BASE, "reader", "x", http=mlflow),
    )


def test_staging_app_records_and_reports_metrics(staging_app):
    assert staging_app.state.shadow.tick() == "recorded"

    metrics = staging_app.state.metrics
    assert metric(metrics, "shadow_records_total", result="recorded") == 1
    assert metric(metrics, "shadow_last_bar_timestamp_seconds") == BAR.timestamp()


def test_shadow_test_runs_in_the_background_while_the_server_is_up(staging_app, server):
    staging_app.state.shadow_loop.interval = 0.05
    store = ShadowStore(fakeredis.FakeRedis(server=server))

    with TestClient(staging_app):
        deadline = time.monotonic() + 5
        while not store.read(COIN, "crypto-watch-regime/7") and time.monotonic() < deadline:
            time.sleep(0.05)
        assert len(store.read(COIN, "crypto-watch-regime/7")) == 1

    assert staging_app.state.shadow_loop._thread is None


def test_no_shadow_test_without_a_champion(model_artifact, server):
    online = RedisOnlineStore(fakeredis.FakeRedis(server=server))

    application = create_app(model_artifact, online_store=online)

    assert application.state.shadow is None
    assert application.state.shadow_loop is None


def test_hours_recorded_during_chaos_are_marked(staging):
    staging.store.announce_chaos(600)

    assert staging.recorder.tick() == "recorded"
    [record] = staging.records()
    assert record.disturbed


def test_a_record_from_before_disturbed_existed_reads_as_undisturbed(staging):
    staging.recorder.tick()
    [record] = staging.records()
    old = json.loads(record.to_json())
    del old["disturbed"]

    assert ShadowRecord.from_json(json.dumps(old)).disturbed is False


def test_the_chaos_announcement_expires(staging, server):
    staging.store.announce_chaos(60)

    ttl = fakeredis.FakeRedis(server=server).ttl("crypto-watch:chaos:active")
    assert 0 < ttl <= 60
    assert staging.store.chaos_active()
