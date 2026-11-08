"""Minimal CoinGecko Demo API client."""

import os
from typing import Any, Protocol

import pandas as pd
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
        raise RuntimeError(f"{API_KEY_ENV} is not set. Copy .env.example to .env and add your key.")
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


def market_chart_to_frame(payload: dict[str, Any]) -> pd.DataFrame:
    """Combine a market chart's price and volume series into one table.

    Returns columns timestamp (UTC), price, volume, sorted by time with no
    duplicate timestamps. Works for any granularity (5-minute, hourly, daily).
    """
    prices = pd.DataFrame(payload["prices"], columns=["timestamp", "price"])
    volumes = pd.DataFrame(payload["total_volumes"], columns=["timestamp", "volume"])
    if prices.empty:
        raise ValueError("CoinGecko returned no price data")

    frame = prices.merge(volumes, on="timestamp", how="inner")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    return (
        frame.drop_duplicates(subset="timestamp", keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
