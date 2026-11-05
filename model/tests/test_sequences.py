import numpy as np
import pandas as pd
import pytest

from model.sequences import Standardizer, make_windows, time_split


def hourly(n: int, start: str = "2026-01-01T00:00") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="1h", tz="UTC")


def table(index: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.Series]:
    # Feature value = row position, so windows are easy to check.
    features = pd.DataFrame(
        {"a": np.arange(len(index), dtype=float), "b": -np.arange(len(index), dtype=float)},
        index=index,
    )
    labels = pd.Series(np.arange(len(index)) % 3, index=index)
    return features, labels


def test_each_window_is_the_rows_ending_at_its_label():
    features, labels = table(hourly(10))

    x, y, ends = make_windows(features, labels, seq_len=4)

    assert x.shape == (7, 4, 2)
    assert x[0, :, 0].tolist() == [0, 1, 2, 3]
    assert ends[0] == features.index[3]
    assert y[0] == labels.iloc[3]
    assert x.dtype == np.float32 and y.dtype == np.int64


def test_windows_spanning_missing_hours_are_skipped():
    index = hourly(10).delete([5])  # one missing hour
    features, labels = table(index)

    _, _, ends = make_windows(features, labels, seq_len=3)

    # Windows ending at 06:00 and 07:00 would include the 05:00 gap.
    assert pd.Timestamp("2026-01-01T06:00", tz="UTC") not in ends
    assert pd.Timestamp("2026-01-01T07:00", tz="UTC") not in ends
    assert pd.Timestamp("2026-01-01T08:00", tz="UTC") in ends


def test_unlabeled_bars_get_no_window():
    features, labels = table(hourly(10))

    _, _, ends = make_windows(features, labels.iloc[:-2], seq_len=3)

    assert ends[-1] == features.index[7]


def test_time_split_is_ordered_and_embargoed():
    times = hourly(100)

    train, val, test = time_split(times, embargo=pd.Timedelta(hours=6))

    assert times[train].max() < times[val].min() < times[val].max() < times[test].min()
    assert times[val[0]] - times[train[-1]] > pd.Timedelta(hours=6)
    assert times[test[0]] - times[val[-1]] > pd.Timedelta(hours=6)
    assert test.tolist() == list(range(85, 100))


def test_standardizer_centers_and_scales_training_data():
    rng = np.random.default_rng(0)
    x = rng.normal(5.0, 3.0, size=(50, 4, 2)).astype(np.float32)

    scaler = Standardizer.fit(x)
    scaled = scaler.transform(x).reshape(-1, 2)

    assert scaled.mean(axis=0) == pytest.approx([0, 0], abs=1e-5)
    assert scaled.std(axis=0) == pytest.approx([1, 1], abs=1e-5)


def test_standardizer_handles_constant_features_and_round_trips():
    x = np.ones((5, 3, 2), dtype=np.float32)

    scaler = Standardizer.fit(x)

    assert scaler.std == (1.0, 1.0)
    assert np.allclose(scaler.transform(x), 0)
    assert Standardizer.from_dict(scaler.to_dict()) == scaler
