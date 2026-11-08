import pandas as pd
import pytest
import requests

from streamer.coingecko import (
    API_KEY_ENV,
    fetch_market_chart,
    market_chart_to_frame,
    read_api_key,
)
from streamer.tests.fakes import FakeHttp, FakeResponse, market_chart_payload

HOUR_MS = 3_600_000
T0 = int(pd.Timestamp("2026-01-01T00:00:00Z").timestamp() * 1000)


def test_fetch_market_chart_sends_key_and_params():
    http = FakeHttp(FakeResponse({"prices": []}))

    result = fetch_market_chart("bitcoin", 90, "test-key", http=http)

    assert result == {"prices": []}
    url, kwargs = http.calls[0]
    assert url.endswith("/coins/bitcoin/market_chart")
    assert kwargs["params"] == {"vs_currency": "usd", "days": 90}
    assert kwargs["headers"] == {"x-cg-demo-api-key": "test-key"}
    assert kwargs["timeout"] > 0


def test_fetch_market_chart_raises_on_http_error():
    http = FakeHttp(FakeResponse({}, status_code=429))

    with pytest.raises(requests.HTTPError):
        fetch_market_chart("bitcoin", 90, "test-key", http=http)


def test_read_api_key_from_environment(monkeypatch):
    monkeypatch.setenv(API_KEY_ENV, "abc123")

    assert read_api_key() == "abc123"


def test_read_api_key_missing_raises(monkeypatch):
    monkeypatch.delenv(API_KEY_ENV, raising=False)

    with pytest.raises(RuntimeError, match=API_KEY_ENV):
        read_api_key()


def test_market_chart_to_frame_combines_sorts_and_dedupes():
    raw = market_chart_payload(
        [
            (T0 + HOUR_MS, 101.0, 11.0),
            (T0, 100.0, 10.0),
            (T0 + HOUR_MS, 102.0, 12.0),  # duplicate timestamp: keep the last
        ]
    )

    frame = market_chart_to_frame(raw)

    assert list(frame.columns) == ["timestamp", "price", "volume"]
    assert list(frame.price) == [100.0, 102.0]
    assert list(frame.volume) == [10.0, 12.0]
    assert frame.timestamp.iloc[0] == pd.Timestamp("2026-01-01T00:00:00Z")
    assert str(frame.timestamp.dt.tz) == "UTC"


def test_market_chart_to_frame_rejects_empty_payload():
    with pytest.raises(ValueError, match="no price data"):
        market_chart_to_frame(market_chart_payload([]))
