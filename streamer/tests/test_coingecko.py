import pytest
import requests

from streamer.coingecko import API_KEY_ENV, fetch_market_chart, read_api_key
from streamer.tests.fakes import FakeHttp, FakeResponse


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
