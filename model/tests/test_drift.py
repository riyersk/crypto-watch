import json

import numpy as np
import pandas as pd
import pytest
from prometheus_client.parser import text_string_to_metric_families

from features.build import FEATURE_COLUMNS
from model import drift, drift_thresholds

NOW = pd.Timestamp("2026-11-08T20:00Z")
REF = drift.Reference("crypto-watch-regime/3", pd.Timestamp("2026-11-01T00:00Z"))
THRESHOLDS = dict.fromkeys(FEATURE_COLUMNS, 0.3)


def frame(start, hours: int, shift: dict[str, float] | None = None, seed: int = 0):
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=hours, freq="h")
    data = {f: rng.normal((shift or {}).get(f, 0.0), 1.0, hours) for f in FEATURE_COLUMNS}
    return pd.DataFrame(data, index=index)


@pytest.fixture
def reference():
    return frame("2026-08-01T00:00Z", 90 * 24)


def live(shift=None, end=NOW, seed=1):
    return frame(end - pd.Timedelta(hours=167), 168, shift, seed)


# ---- Hours over the threshold ----


def test_a_feature_newly_over_counts_one_hour():
    counts, state = drift.hours_over({"macd": True, "rsi_14": False}, NOW, {})

    assert counts == {"macd": 1, "rsi_14": 0}
    assert state == {"macd": NOW.isoformat()}


def test_a_feature_still_over_keeps_counting():
    earlier = {"macd": (NOW - pd.Timedelta(hours=3)).isoformat()}

    counts, state = drift.hours_over({"macd": True}, NOW, earlier)

    assert counts == {"macd": 4}
    assert state == earlier


def test_a_feature_back_under_starts_again():
    counts, state = drift.hours_over({"macd": False}, NOW, {"macd": NOW.isoformat()})

    assert counts == {"macd": 0}
    assert state == {}


# ---- Measuring ----


def test_no_drift_when_live_looks_like_training(reference):
    result, state = drift.measure(reference, live(), THRESHOLDS, {}, REF)

    assert max(result.statistics.values()) < 0.3
    assert result.drifting == []
    assert state == {}
    assert result.live_hours == 168
    assert result.newest_hour == NOW


def test_a_shifted_feature_drifts_once_sustained(reference):
    shifted = live({"volatility_24h": 2.0})

    first, state = drift.measure(reference, shifted, THRESHOLDS, {}, REF, required_hours=2)
    assert first.statistics["volatility_24h"] > 0.5
    assert first.hours_over["volatility_24h"] == 1
    assert first.drifting == []

    later = live({"volatility_24h": 2.0}, end=NOW + pd.Timedelta("1h"))
    second, _ = drift.measure(reference, later, THRESHOLDS, state, REF, required_hours=2)
    assert second.hours_over["volatility_24h"] == 2
    assert second.drifting == ["volatility_24h"]


def test_a_small_scale_injects_drift_on_every_feature(reference):
    result, _ = drift.measure(reference, live(), THRESHOLDS, {}, REF, scale=0.0, required_hours=1)

    assert result.drifting == sorted(FEATURE_COLUMNS)
    assert set(result.thresholds.values()) == {0.0}


def test_nothing_to_compare_is_an_error(reference):
    with pytest.raises(ValueError):
        drift.measure(reference, live().iloc[:0], THRESHOLDS, {}, REF)


# ---- The production model's training data ----


class Registry:
    def __init__(self, params, start_time=1_761_955_200_000):
        self.params = params
        self.start_time = start_time

    def alias_version(self, ref):
        assert (ref.name, ref.alias) == ("crypto-watch-regime", "production")
        return {"version": "3", "run_id": "run3", "creation_timestamp": "1762000000000"}

    def run(self, run_id):
        assert run_id == "run3"
        params = [{"key": k, "value": v} for k, v in self.params.items()]
        return {"info": {"start_time": str(self.start_time)}, "data": {"params": params}}


def test_reference_comes_from_the_production_runs_lineage():
    registry = Registry(
        {
            "data.as_of": "2026-11-01T00:00:00+00:00",
            "data.first_bar": "2026-08-01T00:00:00+00:00",
            "data.last_bar": "2026-10-31T23:00:00+00:00",
        }
    )

    ref = drift.production_reference(registry)

    assert ref.registry_version == "crypto-watch-regime/3"
    assert ref.as_of == pd.Timestamp("2026-11-01T00:00Z")
    assert ref.first_bar == pd.Timestamp("2026-08-01T00:00Z")
    assert ref.last_bar == pd.Timestamp("2026-10-31T23:00Z")
    assert ref.created == pd.Timestamp(1_762_000_000_000, unit="ms", tz="UTC")


def test_a_run_trained_from_a_file_uses_its_start_time():
    ref = drift.production_reference(Registry({"data.source": "file"}))

    assert ref.as_of == pd.Timestamp(1_761_955_200_000, unit="ms", tz="UTC")
    assert ref.first_bar is None


def test_reference_features_are_limited_to_the_training_bars(monkeypatch, reference):
    seen = {}

    def fake_frame(root, coin, as_of=None):
        seen["as_of"] = as_of
        return reference

    monkeypatch.setattr(drift, "feature_frame", fake_frame)
    ref = drift.Reference(
        "crypto-watch-regime/3",
        pd.Timestamp("2026-11-01T00:00Z"),
        pd.Timestamp("2026-09-01T00:00Z"),
        pd.Timestamp("2026-09-30T23:00Z"),
    )

    features = drift.reference_features("raw", "bitcoin", ref)

    assert seen["as_of"] == ref.as_of
    assert features.index.min() == ref.first_bar
    assert features.index.max() == ref.last_bar


# ---- State, metrics, command line ----


def test_state_resets_when_production_changes(tmp_path):
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"model": "crypto-watch-regime/3", "since": {"macd": "x"}}))

    assert drift.read_state(path, "crypto-watch-regime/3") == {"macd": "x"}
    assert drift.read_state(path, "crypto-watch-regime/7") == {}
    assert drift.read_state(tmp_path / "missing.json", "crypto-watch-regime/3") == {}


@pytest.mark.parametrize("content", ["", "not json", "[]", '{"model": "crypto-watch-regime/3"}'])
def test_an_empty_or_damaged_state_file_starts_the_counts_again(tmp_path, content):
    path = tmp_path / "state.json"
    path.write_text(content)

    assert drift.read_state(path, "crypto-watch-regime/3") == {}


def test_metrics_file_for_node_exporter(reference, tmp_path):
    result, _ = drift.measure(reference, live({"macd": 2.0}), THRESHOLDS, {}, REF)
    path = tmp_path / "drift.prom"

    drift.write_metrics(result, path, NOW)

    samples = {
        (s.name, s.labels.get("feature")): s.value
        for family in text_string_to_metric_families(path.read_text())
        for s in family.samples
    }
    assert samples[("crypto_watch_feature_drift_ks", "macd")] == pytest.approx(
        result.statistics["macd"]
    )
    assert samples[("crypto_watch_feature_drift_threshold", "macd")] == 0.3
    assert samples[("crypto_watch_feature_drift_hours", "macd")] == 1
    assert samples[("crypto_watch_drift_required_hours", None)] == 6
    assert samples[("crypto_watch_drift_last_run_timestamp_seconds", None)] == NOW.timestamp()
    assert ("crypto_watch_production_model_created_timestamp_seconds", None) not in samples


def test_metrics_include_when_the_production_model_was_registered(reference, tmp_path):
    registered = pd.Timestamp("2026-11-02T00:00Z")
    created = drift.Reference(REF.registry_version, REF.as_of, created=registered)
    result, _ = drift.measure(reference, live(), THRESHOLDS, {}, created)
    path = tmp_path / "drift.prom"

    drift.write_metrics(result, path, NOW)

    samples = {
        s.name: s.value
        for family in text_string_to_metric_families(path.read_text())
        for s in family.samples
    }
    assert (
        samples["crypto_watch_production_model_created_timestamp_seconds"]
        == registered.timestamp()
    )


def test_main_counts_hours_across_runs(reference, tmp_path, monkeypatch, capsys):
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text(json.dumps({"thresholds": THRESHOLDS}))
    state = tmp_path / "state.json"
    current = {"live": live({"macd": 2.0})}
    monkeypatch.setattr(drift, "production_reference", lambda client: REF)
    monkeypatch.setattr(drift.RegistryClient, "from_env", classmethod(lambda cls: None))
    monkeypatch.setattr(drift, "reference_features", lambda root, coin, ref: reference)
    monkeypatch.setattr(drift, "live_features", lambda root, coin: current["live"])
    monkeypatch.setenv("DRIFT_REQUIRED_HOURS", "2")
    args = ["--root", "raw", "--state", str(state), "--thresholds", str(thresholds)]

    assert drift.main([*args, "--textfile", str(tmp_path / "drift.prom")]) == 0
    assert json.loads(capsys.readouterr().out)["hours_over"]["macd"] == 1

    current["live"] = live({"macd": 2.0}, end=NOW + pd.Timedelta("1h"))
    assert drift.main(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["hours_over"]["macd"] == 2
    assert out["drifting"] == ["macd"]


# ---- Measuring the thresholds ----


def test_thresholds_come_from_the_archives_own_weeks():
    features = frame("2026-07-01T00:00Z", 100 * 24)

    statistics = drift_thresholds.weekly_statistics(features, reference_days=30)
    measured = drift_thresholds.thresholds(statistics, quantile=0.95)

    assert len(statistics) >= 60
    assert set(measured) == set(FEATURE_COLUMNS)
    for feature in FEATURE_COLUMNS:
        assert measured[feature] == pytest.approx(np.quantile(statistics[feature], 0.95), abs=1e-4)
        assert 0 < measured[feature] < 0.5


def test_windows_with_missing_hours_are_skipped():
    features = frame("2026-07-01T00:00Z", 100 * 24)
    gappy = features.drop(features.index[-48 * 24 :: 2])  # every other hour of the last 48 days

    full = drift_thresholds.weekly_statistics(features, reference_days=30)
    partial = drift_thresholds.weekly_statistics(gappy, reference_days=30)

    assert len(partial) < len(full)


def test_too_little_history_is_an_error():
    statistics = drift_thresholds.weekly_statistics(frame("2026-07-01T00:00Z", 40 * 24), 30)

    with pytest.raises(ValueError):
        drift_thresholds.thresholds(statistics)
