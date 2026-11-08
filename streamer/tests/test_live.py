import fakeredis
import numpy as np
import pandas as pd
import pytest

from feature_store.online import RedisOnlineStore
from streamer import archive, live
from streamer.coingecko import API_KEY_ENV
from streamer.raw import RawSeries, read_raw
from streamer.tests.fakes import market_chart_payload

NOW = pd.Timestamp("2026-01-20T10:03:00Z")
FIVE_MIN = RawSeries("coingecko", "5min", "bitcoin")
HOURLY = RawSeries("coingecko", "1h", "bitcoin")


def ms(t: pd.Timestamp) -> int:
    return int(t.timestamp() * 1000)


def price_at(t: pd.Timestamp) -> float:
    """Deterministic, random-looking price, identical in both series at the same time."""
    rng = np.random.default_rng(int(t.timestamp()))
    return float(100 * np.exp(rng.normal(0, 0.05)))


class FakeCoinGecko:
    """Serves CoinGecko-shaped windows ending at the request time, and records each call."""

    def __init__(self, now: pd.Timestamp) -> None:
        self.now = now
        self.calls: list[int] = []

    def __call__(self, coin: str, days: int, api_key: str) -> dict:
        self.calls.append(days)
        step = "5min" if days == 1 else "1h"
        end = self.now.floor(step)
        start = (self.now - pd.Timedelta(days=days)).ceil(step)
        times = pd.date_range(start=start, end=end, freq=step)
        points = [(ms(t), price_at(t), 1e9) for t in times]
        points.append((ms(self.now), 999.0, 1e9))  # the live point, dropped by the archive
        return market_chart_payload(points)


@pytest.fixture
def coingecko(monkeypatch):
    fake = FakeCoinGecko(NOW)
    monkeypatch.setattr(archive, "fetch_market_chart", fake)
    return fake


@pytest.fixture
def store():
    return RedisOnlineStore(fakeredis.FakeRedis())


@pytest.mark.parametrize(
    ("behind", "days"),
    [("1h", None), ("11h59min", None), ("12h", 2), ("30h", 3), ("5D", 6), ("200D", 90)],
)
def test_hourly_days_needed(behind, days):
    assert live.hourly_days_needed(NOW - pd.Timedelta(behind), NOW) == days


def test_empty_archive_fetches_all_available_hourly_history():
    assert live.hourly_days_needed(None, NOW) == 90


def test_first_run_fetches_both_series_and_fills_the_online_store(tmp_path, coingecko, store):
    result = live.run_once("bitcoin", tmp_path, "key", store, now=NOW)

    assert coingecko.calls == [1, 90]
    assert len(read_raw(tmp_path, FIVE_MIN)) == 288
    assert result.window_written
    assert result.window.bar_time == pd.Timestamp("2026-01-20T10:00Z")
    assert store.read("bitcoin").bar_time == result.window.bar_time


def test_regular_runs_poll_only_five_minute_data(tmp_path, coingecko, store):
    live.run_once("bitcoin", tmp_path, "key", store, now=NOW)
    later = NOW + pd.Timedelta("5min")
    coingecko.now = later

    result = live.run_once("bitcoin", tmp_path, "key", store, now=later)

    assert coingecko.calls == [1, 90, 1]
    assert result.hourly_days is None
    assert result.window is None  # 10:00 is still the newest completed hour


def test_newest_hour_comes_from_the_five_minute_series(tmp_path, coingecko, store):
    live.run_once("bitcoin", tmp_path, "key", store, now=NOW)
    next_hour = pd.Timestamp("2026-01-20T11:03Z")
    coingecko.now = next_hour

    result = live.run_once("bitcoin", tmp_path, "key", store, now=next_hour)

    assert result.hourly_days is None  # no hourly fetch...
    assert store.read("bitcoin").bar_time == pd.Timestamp("2026-01-20T11:00Z")  # ...yet current
    newest_hourly = read_raw(tmp_path, HOURLY).timestamp.iloc[-1]
    assert newest_hourly == pd.Timestamp("2026-01-20T10:00Z")


def test_after_an_outage_one_hourly_call_fills_the_gap(tmp_path, coingecko, store):
    live.run_once("bitcoin", tmp_path, "key", store, now=NOW)
    back = NOW + pd.Timedelta(days=4, hours=2)
    coingecko.now = back

    live.run_once("bitcoin", tmp_path, "key", store, now=back)

    assert coingecko.calls == [1, 90, 1, 6]
    hours = read_raw(tmp_path, HOURLY).timestamp
    gap = hours[(hours > NOW) & (hours <= back)]
    assert len(gap) == 4 * 24 + 2  # every hour of the outage recovered
    assert store.read("bitcoin").bar_time == back.floor("h")


def test_without_a_store_only_the_archive_is_updated(tmp_path, coingecko):
    result = live.run_once("bitcoin", tmp_path, "key", None, now=NOW)

    assert result.window is None
    assert not read_raw(tmp_path, HOURLY).empty


def test_missing_window_is_reported(tmp_path, monkeypatch, store):
    fake = FakeCoinGecko(NOW)
    monkeypatch.setattr(archive, "fetch_market_chart", fake)
    monkeypatch.setattr(live, "hourly_days_needed", lambda latest, now: 2)  # too little history

    result = live.run_once("bitcoin", tmp_path, "key", store, now=NOW)

    assert result.window is None
    assert "no complete feature window" in result.notes[0]


def test_five_minute_window_must_be_one_day(tmp_path, coingecko):
    with pytest.raises(ValueError, match="days=1"):
        archive.archive_granularity("bitcoin", "5min", tmp_path, "key", now=NOW, days=2)


def test_main_runs_once_and_reports(tmp_path, coingecko, monkeypatch, capsys):
    monkeypatch.setenv(API_KEY_ENV, "test-key")
    monkeypatch.delenv("REDIS_URL", raising=False)

    live.main(["--root", str(tmp_path)])

    assert "online store: skipped (no REDIS_URL)" in capsys.readouterr().out


def test_main_writes_to_redis_when_configured(tmp_path, coingecko, monkeypatch, capsys):
    monkeypatch.setenv(API_KEY_ENV, "test-key")
    fake = RedisOnlineStore(fakeredis.FakeRedis())
    monkeypatch.setattr(live.RedisOnlineStore, "from_url", classmethod(lambda cls, url: fake))

    live.main(["--root", str(tmp_path), "--redis-url", "redis://example:6379/0"])

    assert "online store: stored window ending" in capsys.readouterr().out
    assert fake.read("bitcoin") is not None
