import fakeredis
import numpy as np
import pandas as pd
import pytest

from feature_store.online import KEY_PREFIX, OnlineWindow, RedisOnlineStore
from features.build import FEATURE_COLUMNS


def ts(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz="UTC")


def make_window(bar_time: str = "2026-11-05T14:00", seed: int = 0, coin="bitcoin"):
    rng = np.random.default_rng(seed)
    return OnlineWindow(
        coin=coin,
        bar_time=ts(bar_time),
        feature_columns=tuple(FEATURE_COLUMNS),
        values=rng.normal(size=(24, len(FEATURE_COLUMNS))),
        written_at=ts("2026-11-05T14:05"),
    )


@pytest.fixture
def store():
    return RedisOnlineStore(fakeredis.FakeRedis())


def assert_same_window(actual: OnlineWindow, expected: OnlineWindow) -> None:
    assert actual.coin == expected.coin
    assert actual.bar_time == expected.bar_time
    assert actual.written_at == expected.written_at
    assert actual.feature_columns == expected.feature_columns
    np.testing.assert_array_equal(actual.values, expected.values)  # exact, not approximate


def test_window_round_trips_exactly(store):
    window = make_window()

    assert store.write(window)

    assert_same_window(store.read("bitcoin"), window)


def test_missing_coin_reads_as_none(store):
    assert store.read("dogecoin") is None


def test_coins_are_stored_under_separate_keys(store):
    store.write(make_window(coin="bitcoin", seed=1))
    store.write(make_window(coin="ethereum", seed=2))

    assert store.client.exists(f"{KEY_PREFIX}:bitcoin", f"{KEY_PREFIX}:ethereum") == 2
    assert not np.array_equal(store.read("bitcoin").values, store.read("ethereum").values)


def test_newer_window_replaces_older(store):
    store.write(make_window("2026-11-05T13:00"))

    assert store.write(make_window("2026-11-05T14:00"))
    assert store.read("bitcoin").bar_time == ts("2026-11-05T14:00")


def test_older_window_does_not_replace_newer(store):
    store.write(make_window("2026-11-05T14:00", seed=1))

    assert not store.write(make_window("2026-11-05T13:00", seed=2))
    assert_same_window(store.read("bitcoin"), make_window("2026-11-05T14:00", seed=1))


def test_window_for_the_same_hour_is_replaced(store):
    store.write(make_window(seed=1))

    assert store.write(make_window(seed=2))
    assert_same_window(store.read("bitcoin"), make_window(seed=2))


def test_age_is_time_since_the_newest_hour_closed():
    window = make_window("2026-11-05T14:00")

    assert window.age(ts("2026-11-05T15:30")) == pd.Timedelta("90min")


def test_times_are_read_back_in_utc(store):
    store.write(make_window())

    assert str(store.read("bitcoin").bar_time.tz) == "UTC"


def test_values_must_match_the_feature_columns():
    with pytest.raises(ValueError, match="shape"):
        OnlineWindow(
            coin="bitcoin",
            bar_time=ts("2026-11-05T14:00"),
            feature_columns=("a", "b"),
            values=np.zeros((24, 3)),
            written_at=ts("2026-11-05T14:05"),
        )


def test_nan_values_are_rejected(store):
    window = make_window()
    window.values[0, 0] = np.nan

    with pytest.raises(ValueError):
        store.write(window)
