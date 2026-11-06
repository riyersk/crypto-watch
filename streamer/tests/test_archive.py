import pandas as pd

from streamer import archive
from streamer.coingecko import API_KEY_ENV
from streamer.raw import RawSeries, read_raw
from streamer.tests.fakes import market_chart_payload

HOUR_MS = 3_600_000
T0 = int(pd.Timestamp("2026-01-01T22:00:00Z").timestamp() * 1000)
NOW = pd.Timestamp("2026-01-02T01:17:00Z")


def payload(n: int = 4, live: bool = True) -> dict:
    points = [(T0 + i * HOUR_MS, 100.0 + i, 10.0) for i in range(n)]
    if live:  # CoinGecko appends a point at the moment of the request
        points.append((int(NOW.timestamp() * 1000), 999.0, 10.0))
    return market_chart_payload(points)


def fake_fetcher(calls: list):
    def fake_fetch(coin, days, api_key):
        calls.append((coin, days, api_key))
        return payload()

    return fake_fetch


def test_archive_granularity_writes_raw_rows_with_received_at(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "fetch_market_chart", fake_fetcher([]))

    archive.archive_granularity("bitcoin", "1h", tmp_path, "key", now=NOW)

    data = read_raw(tmp_path, RawSeries("coingecko", "1h", "bitcoin"))
    assert data.price.tolist() == [100.0, 101.0, 102.0, 103.0]  # live point dropped
    assert (data.received_at == NOW).all()


def test_rerunning_keeps_the_first_received_at_for_unchanged_values(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "fetch_market_chart", fake_fetcher([]))
    later = NOW + pd.Timedelta(hours=12)

    archive.archive_granularity("bitcoin", "1h", tmp_path, "key", now=NOW)
    archive.archive_granularity("bitcoin", "1h", tmp_path, "key", now=later)

    data = read_raw(tmp_path, RawSeries("coingecko", "1h", "bitcoin"))
    assert len(data) == 4
    assert (data.received_at == NOW).all()


def test_main_archives_every_granularity_under_its_own_series(tmp_path, monkeypatch):
    monkeypatch.setenv(API_KEY_ENV, "test-key")
    calls = []
    monkeypatch.setattr(archive, "fetch_market_chart", fake_fetcher(calls))

    paths = archive.main(["--coin", "bitcoin", "--root", str(tmp_path)])

    # 1 day of history returns 5-minute points; 2 days returns hourly points.
    assert sorted(calls) == [("bitcoin", 1, "test-key"), ("bitcoin", 2, "test-key")]
    assert set(paths) == {"5min", "1h"}
    for granularity in ("5min", "1h"):
        assert not read_raw(tmp_path, RawSeries("coingecko", granularity, "bitcoin")).empty


def test_main_can_archive_a_single_granularity(tmp_path, monkeypatch):
    monkeypatch.setenv(API_KEY_ENV, "test-key")
    calls = []
    monkeypatch.setattr(archive, "fetch_market_chart", fake_fetcher(calls))

    paths = archive.main(["--root", str(tmp_path), "--granularity", "1h"])

    assert calls == [("bitcoin", 2, "test-key")]
    assert list(paths) == ["1h"]
