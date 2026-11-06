import fakeredis
import numpy as np
import pandas as pd
import pytest

from feature_store import materialize as mat
from feature_store.online import RedisOnlineStore
from feature_store.tests.helpers import make_bars, write_bars
from features.build import FEATURE_COLUMNS

NOW = pd.Timestamp("2026-03-01T00:00Z")


@pytest.fixture
def store():
    return RedisOnlineStore(fakeredis.FakeRedis())


def test_window_ends_at_the_newest_hour(tmp_path):
    bars = make_bars()
    write_bars(tmp_path, bars, "2026-02-01T00:00Z")

    window = mat.compute_window(tmp_path, now=NOW)

    assert window.bar_time == bars.index[-1]
    assert window.values.shape == (24, len(FEATURE_COLUMNS))
    assert window.feature_columns == tuple(FEATURE_COLUMNS)
    assert window.written_at == NOW


def test_window_is_none_until_there_is_enough_history(tmp_path):
    # 168 hours give one feature row; a 24-hour window needs 191.
    write_bars(tmp_path, make_bars(190), "2026-02-01T00:00Z")

    assert mat.compute_window(tmp_path) is None


def test_window_is_none_right_after_an_outage(tmp_path):
    bars = make_bars(400)
    bars = bars.drop(bars.index[-10:-7])  # 3 hours missing near the end
    write_bars(tmp_path, bars, "2026-02-01T00:00Z")

    assert mat.compute_window(tmp_path) is None


def test_materialize_writes_the_window(tmp_path, store):
    write_bars(tmp_path, make_bars(), "2026-02-01T00:00Z")

    window, written = mat.materialize(store, tmp_path, now=NOW)

    assert written
    np.testing.assert_array_equal(store.read("bitcoin").values, window.values)


def test_materialize_never_goes_back_in_time(tmp_path, store):
    bars = make_bars()
    write_bars(tmp_path, bars)  # each hour arrives 5 minutes after it closes
    mat.materialize(store, tmp_path)
    earlier = bars.index[250] + pd.Timedelta("10min")

    window, written = mat.materialize(store, tmp_path, as_of=earlier)

    assert window.bar_time == bars.index[250]
    assert not written
    assert store.read("bitcoin").bar_time == bars.index[-1]


def test_main_reports_the_stored_window(tmp_path, monkeypatch, capsys):
    write_bars(tmp_path, make_bars(), "2026-02-01T00:00Z")
    fake = RedisOnlineStore(fakeredis.FakeRedis())
    monkeypatch.setattr(mat.RedisOnlineStore, "from_url", classmethod(lambda cls, url: fake))

    assert mat.main(["--raw-root", str(tmp_path)]) == 0

    assert "Stored bitcoin window ending" in capsys.readouterr().out
    assert fake.read("bitcoin") is not None


def test_main_fails_without_a_complete_window(tmp_path, monkeypatch, capsys):
    write_bars(tmp_path, make_bars(100), "2026-02-01T00:00Z")
    fake = RedisOnlineStore(fakeredis.FakeRedis())
    monkeypatch.setattr(mat.RedisOnlineStore, "from_url", classmethod(lambda cls, url: fake))

    assert mat.main(["--raw-root", str(tmp_path)]) == 1

    assert "No complete 24-hour window" in capsys.readouterr().err
