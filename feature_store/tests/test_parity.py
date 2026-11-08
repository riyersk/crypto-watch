"""Train/serve parity: the online store must serve exactly what training used.

For several past hours, the window the online store would have held at that
hour (computed with only the data received by then) must equal the window
training builds for the same hour with model.sequences.make_windows.
"""

import fakeredis
import numpy as np
import pandas as pd
import pytest

from feature_store import WINDOW_BARS
from feature_store.materialize import materialize
from feature_store.online import RedisOnlineStore
from feature_store.tests.helpers import make_bars, write_bars
from model.dataset import load_raw_bars, make_dataset
from model.sequences import make_windows

DELAY = pd.Timedelta("5min")  # each hour is received 5 minutes after it closes


@pytest.fixture
def archive(tmp_path):
    bars = make_bars(400)
    write_bars(tmp_path, bars, delay="5min")
    return tmp_path, bars


def training_windows(root):
    features, labels = make_dataset(load_raw_bars(root))
    x, _, ends = make_windows(features, labels, WINDOW_BARS)
    return dict(zip(ends, x, strict=True))


def test_online_windows_match_training_windows(archive):
    root, _ = archive
    training = training_windows(root)
    hours = list(training)[:: max(len(training) // 8, 1)]  # ~8 hours spread over the data
    assert len(hours) >= 5

    for hour in hours:
        store = RedisOnlineStore(fakeredis.FakeRedis())
        materialize(store, root, as_of=hour + DELAY)
        served = store.read("bitcoin")

        assert served.bar_time == hour
        # make_windows stores float32; the predictor casts served windows the same way.
        np.testing.assert_array_equal(served.values.astype(np.float32), training[hour])


def test_online_window_ignores_revisions_received_later(archive):
    root, bars = archive
    hour = bars.index[300]
    store = RedisOnlineStore(fakeredis.FakeRedis())
    materialize(store, root, as_of=hour + DELAY)
    before = store.read("bitcoin").values

    # A later fetch revises every price; the window as known at `hour` must not change.
    write_bars(root, bars.assign(price=bars.price * 1.1), "2026-06-01T00:00Z")
    again = RedisOnlineStore(fakeredis.FakeRedis())
    materialize(again, root, as_of=hour + DELAY)

    np.testing.assert_array_equal(again.read("bitcoin").values, before)
