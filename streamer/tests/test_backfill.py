import pandas as pd
import pytest

from streamer import backfill
from streamer.coingecko import API_KEY_ENV

HOUR_MS = 3_600_000
T0 = int(pd.Timestamp("2026-01-01T00:00:00Z").timestamp() * 1000)


def payload(points: list[tuple[int, float, float]]) -> dict:
    return {
        "prices": [[t, price] for t, price, _ in points],
        "market_caps": [[t, 0.0] for t, _, _ in points],
        "total_volumes": [[t, volume] for t, _, volume in points],
    }


def test_to_hourly_frame_combines_sorts_and_dedupes():
    raw = payload(
        [
            (T0 + HOUR_MS, 101.0, 11.0),
            (T0, 100.0, 10.0),
            (T0 + HOUR_MS, 102.0, 12.0),  # duplicate timestamp: keep the last
        ]
    )

    frame = backfill.to_hourly_frame(raw)

    assert list(frame.columns) == ["timestamp", "price", "volume"]
    assert list(frame.price) == [100.0, 102.0]
    assert list(frame.volume) == [10.0, 12.0]
    assert frame.timestamp.iloc[0] == pd.Timestamp("2026-01-01T00:00:00Z")
    assert str(frame.timestamp.dt.tz) == "UTC"


def test_to_hourly_frame_rejects_empty_payload():
    with pytest.raises(ValueError, match="no price data"):
        backfill.to_hourly_frame(payload([]))


def test_main_writes_parquet(tmp_path, monkeypatch):
    monkeypatch.setenv(API_KEY_ENV, "test-key")
    calls = []

    def fake_fetch(coin, days, api_key):
        calls.append((coin, days, api_key))
        return payload([(T0, 100.0, 10.0), (T0 + HOUR_MS, 101.0, 11.0)])

    monkeypatch.setattr(backfill, "fetch_market_chart", fake_fetch)

    path = backfill.main(["--coin", "ethereum", "--days", "30", "--output-dir", str(tmp_path)])

    assert calls == [("ethereum", 30, "test-key")]
    assert path == tmp_path / "ethereum_hourly_30d.parquet"
    written = pd.read_parquet(path)
    assert len(written) == 2
    assert list(written.columns) == ["timestamp", "price", "volume"]
