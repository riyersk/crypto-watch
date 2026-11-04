"""Minimal CoinGecko Demo API client."""

import os
from typing import Any, Protocol

import requests

API_BASE = "https://api.coingecko.com/api/v3"
API_KEY_ENV = "COINGECKO_API_KEY"
REQUEST_TIMEOUT_SECONDS = 30


class HttpGetter(Protocol):
    """Anything with a requests-style ``get`` (a Session, or a fake in tests)."""

    def get(self, url: str, **kwargs: Any) -> requests.Response: ...


def read_api_key() -> str:
    """Read the Demo API key from the environment."""
    key = os.environ.get(API_KEY_ENV)
    if not key:
        raise RuntimeError(
            f"{API_KEY_ENV} is not set. Copy .env.example to .env and add your key."
        )
    return key


def fetch_market_chart(
    coin: str, days: int, api_key: str, http: HttpGetter | None = None
) -> dict[str, Any]:
    """Fetch price, market cap and volume history for a coin in USD.

    For 2-90 days, CoinGecko returns hourly data points.
    """
    http = http or requests.Session()
    response = http.get(
        f"{API_BASE}/coins/{coin}/market_chart",
        params={"vs_currency": "usd", "days": days},
        headers={"x-cg-demo-api-key": api_key},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()
