import pandas as pd

from streamer import backfill
from streamer.coingecko import API_KEY_ENV
from streamer.tests.fakes import market_chart_payload

HOUR_MS = 3_600_000
T0 = int(pd.Timestamp("2026-01-01T00:00:00Z").timestamp() * 1000)


def test_main_writes_parquet(tmp_path, monkeypatch):
    monkeypatch.setenv(API_KEY_ENV, "test-key")
    calls = []

    def fake_fetch(coin, days, api_key):
        calls.append((coin, days, api_key))
        return market_chart_payload([(T0, 100.0, 10.0), (T0 + HOUR_MS, 101.0, 11.0)])

    monkeypatch.setattr(backfill, "fetch_market_chart", fake_fetch)

    path = backfill.main(["--coin", "ethereum", "--days", "30", "--output-dir", str(tmp_path)])

    assert calls == [("ethereum", 30, "test-key")]
    assert path == tmp_path / "ethereum_hourly_30d.parquet"
    written = pd.read_parquet(path)
    assert len(written) == 2
    assert list(written.columns) == ["timestamp", "price", "volume"]
