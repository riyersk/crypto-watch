import json

import numpy as np
import pandas as pd
import pytest
from prometheus_client.parser import text_string_to_metric_families

from app.predictions import PredictionRecord
from app.shadow import ModelScore
from model import accuracy
from model.evaluate import evaluate, persistence
from model.labels import REGIMES, LabelConfig, make_labels

START = pd.Timestamp("2026-10-20T00:00Z")


@pytest.fixture
def close() -> pd.Series:
    """Ten days of hourly closes that move enough to produce all three regimes."""
    rng = np.random.default_rng(0)
    hours = pd.date_range(START, periods=240, freq="h")
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.008, len(hours)))), index=hours)


def predicted(bar_time, regime: int | None, version: str = "crypto-watch-regime/3"):
    if regime is None:
        score = ModelScore(version, "sha256:x", error="boom")
    else:
        probs = {r: (0.8 if i == regime else 0.1) for i, r in enumerate(REGIMES)}
        score = ModelScore(version, "sha256:x", probs, 1.0)
    return PredictionRecord(bar_time, bar_time + pd.Timedelta("1min"), score)


def test_perfect_predictions_score_like_the_labels(close):
    labels = make_labels(close)
    records = [predicted(t, int(labels[t])) for t in labels.index]

    result = accuracy.resolve(records, close)

    window = labels.index[labels.index > labels.index[-1] - accuracy.WINDOW]
    past = close / close.shift(6) - 1
    window = window[past.loc[window].notna()]
    assert result.resolved == len(window)
    assert result.model_macro_f1 == pytest.approx(1.0)
    expected = evaluate(labels.loc[window].to_numpy(), persistence(past.loc[window], 0.01))
    assert result.persistence_macro_f1 == pytest.approx(expected["macro_f1"])
    assert result.model_versions == ("crypto-watch-regime/3",)


def test_hours_without_an_outcome_yet_are_not_scored(close):
    newest_hours = close.index[-6:]  # their 6-hour outcome is in the future
    records = [predicted(t, 1) for t in newest_hours]

    result = accuracy.resolve(records, close)

    assert result.resolved == 0
    assert result.model_macro_f1 is None
    assert result.logged == 6


def test_only_the_last_seven_days_count(close):
    labels = make_labels(close)
    records = [predicted(t, 1) for t in labels.index]

    result = accuracy.resolve(records, close, window=pd.Timedelta(days=1))

    assert result.resolved == 24
    assert result.newest_resolved == labels.index[-1]


def test_failed_predictions_are_counted_not_scored(close):
    labels = make_labels(close)
    records = [predicted(t, None) for t in labels.index[:5]] + [
        predicted(t, 1) for t in labels.index[5:]
    ]

    result = accuracy.resolve(records, close, LabelConfig())

    assert result.failed == 5
    assert result.logged == len(labels)


def test_no_predictions_at_all(close):
    result = accuracy.resolve([], close)

    assert (result.logged, result.resolved, result.model_macro_f1) == (0, 0, None)


def test_metrics_file_for_node_exporter(close, tmp_path):
    labels = make_labels(close)
    result = accuracy.resolve([predicted(t, int(labels[t])) for t in labels.index], close)
    path = tmp_path / "textfile" / "crypto_watch_accuracy.prom"
    now = pd.Timestamp("2026-10-30T12:00Z")

    accuracy.write_metrics(result, path, now)

    samples = {
        (s.name, s.labels.get("predictor")): s.value
        for family in text_string_to_metric_families(path.read_text())
        for s in family.samples
    }
    assert samples[("crypto_watch_macro_f1", "model")] == pytest.approx(1.0)
    assert ("crypto_watch_macro_f1", "persistence") in samples
    assert samples[("crypto_watch_resolved_hours", None)] == result.resolved
    assert samples[("crypto_watch_accuracy_last_run_timestamp_seconds", None)] == now.timestamp()


def test_metrics_file_without_resolved_hours_has_no_f1(close, tmp_path):
    path = tmp_path / "accuracy.prom"

    accuracy.write_metrics(accuracy.resolve([], close), path, pd.Timestamp("2026-10-30T12:00Z"))

    assert "crypto_watch_macro_f1{" not in path.read_text()
    assert "crypto_watch_resolved_hours" in path.read_text()


def test_main_reads_the_log_and_the_archive(close, tmp_path, monkeypatch, capsys):
    import fakeredis

    from app.predictions import PredictionLog
    from feature_store.online import RedisOnlineStore

    store = RedisOnlineStore(fakeredis.FakeRedis())
    labels = make_labels(close)
    log = PredictionLog(store.client, retention=pd.Timedelta(days=365))
    for t in labels.index:
        log.add("bitcoin", predicted(t, 1))
    monkeypatch.setattr(accuracy, "store_from_env", lambda: store)
    monkeypatch.setattr(accuracy, "load_bars", lambda root, coin: pd.DataFrame({"price": close}))

    path = tmp_path / "accuracy.prom"
    assert accuracy.main(["--root", str(tmp_path), "--textfile", str(path)]) == 0

    out = json.loads(capsys.readouterr().out)
    assert out["logged"] == len(labels)
    assert out["resolved"] > 0
    assert path.exists()
