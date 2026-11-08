import numpy as np
import pandas as pd
import pytest

from feature_store.offline import feature_frame, hourly_points, load_bars, window_ending_at
from feature_store.tests.helpers import FIVE_MIN, make_bars, write_bars
from features.build import FEATURE_COLUMNS, LOOKBACK_BARS, build_features
from streamer.raw import RawSeries


def test_feature_frame_matches_features_built_from_the_same_bars(tmp_path):
    bars = make_bars()
    write_bars(tmp_path, bars, "2026-02-01T00:00Z")

    frame = feature_frame(tmp_path)

    expected = build_features(bars)[FEATURE_COLUMNS]
    # Index resolution (ns or us) depends on how pandas read the file; only values matter.
    pd.testing.assert_frame_equal(
        frame, expected, check_freq=False, check_names=False, check_index_type=False
    )
    assert frame.index[0] == bars.index[LOOKBACK_BARS - 1]


def test_as_of_only_sees_hours_received_by_then(tmp_path):
    bars = make_bars()
    write_bars(tmp_path, bars)  # each hour arrives 5 minutes after it closes
    cutoff = bars.index[250] + pd.Timedelta("10min")

    frame = feature_frame(tmp_path, as_of=cutoff)

    assert frame.index[-1] == bars.index[250]


def test_as_of_ignores_later_revisions(tmp_path):
    bars = make_bars()
    write_bars(tmp_path, bars, "2026-02-01T00:00Z")
    write_bars(tmp_path, bars.assign(price=bars.price * 1.5), "2026-03-01T00:00Z")

    before = load_bars(tmp_path, as_of=pd.Timestamp("2026-02-15T00:00Z"))

    assert before.price.tolist() == pytest.approx(bars.price.tolist())


def test_empty_archive_error_names_the_series(tmp_path):
    series = RawSeries("coingecko", "5min", "bitcoin")
    with pytest.raises(ValueError, match="No 5min bitcoin data"):
        load_bars(tmp_path, series=series)


def test_window_ending_at_returns_consecutive_rows_oldest_first():
    features = build_features(make_bars())
    end = features.index[-1]

    window = window_ending_at(features, end, length=24)

    assert window.shape == (24, len(FEATURE_COLUMNS))
    assert window.dtype == np.float64
    np.testing.assert_array_equal(window, features.iloc[-24:].to_numpy())


def test_window_with_a_missing_hour_is_none():
    features = build_features(make_bars())
    end = features.index[-1]
    holed = features.drop(features.index[-5])

    assert window_ending_at(holed, end, length=24) is None
    assert window_ending_at(holed, end, length=4) is not None


def test_newest_hours_come_from_on_the_hour_five_minute_points(tmp_path):
    bars = make_bars()
    write_bars(tmp_path, bars.iloc[:-3], "2026-02-01T00:00Z")  # hourly series lags 3 hours
    five_min = make_bars(36, seed=5)  # the last 3 hours at 5-minute intervals
    five_min.index = pd.date_range(end=bars.index[-1], periods=36, freq="5min")
    five_min.loc[bars.index[-3:]] = bars.iloc[-3:].to_numpy()  # identical values on the hour
    write_bars(tmp_path, five_min, "2026-02-01T00:00Z", series=FIVE_MIN)

    loaded = load_bars(tmp_path)

    assert list(loaded.index) == list(bars.index)
    assert loaded.price.tolist() == pytest.approx(bars.price.tolist())


def test_hourly_points_win_over_five_minute_points(tmp_path):
    bars = make_bars(10)
    write_bars(tmp_path, bars, "2026-02-01T00:00Z")
    write_bars(tmp_path, bars.assign(price=bars.price * 3), "2026-02-01T00:00Z", series=FIVE_MIN)

    points = hourly_points(tmp_path)

    assert points.price.tolist() == pytest.approx(bars.price.tolist())


def test_five_minute_points_off_the_hour_are_ignored(tmp_path):
    hours = make_bars(3)
    write_bars(tmp_path, hours, "2026-02-01T00:00Z", series=FIVE_MIN)
    off = make_bars(3, seed=9, start="2026-01-01T03:05")
    write_bars(tmp_path, off, "2026-02-01T00:00Z", series=FIVE_MIN)

    points = hourly_points(tmp_path)

    assert list(points.timestamp) == list(hours.index)


def test_five_minute_points_respect_as_of(tmp_path):
    bars = make_bars(10)
    write_bars(tmp_path, bars, series=FIVE_MIN)  # each received 5 minutes after its hour

    points = hourly_points(tmp_path, as_of=bars.index[4] + pd.Timedelta("6min"))

    assert points.timestamp.iloc[-1] == bars.index[4]
