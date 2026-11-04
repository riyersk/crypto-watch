"""Test doubles that stand in for the network."""

from typing import Any

import requests


class FakeResponse:
    def __init__(self, payload: Any, status_code: int = 200) -> None:
        self.payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self.payload


class FakeHttp:
    """Records requests and returns a canned response."""

    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append((url, kwargs))
        return self.response


def market_chart_payload(points: list[tuple[int, float, float]]) -> dict[str, Any]:
    """Build a CoinGecko market chart response from (timestamp_ms, price, volume) points."""
    return {
        "prices": [[t, price] for t, price, _ in points],
        "market_caps": [[t, 0.0] for t, _, _ in points],
        "total_volumes": [[t, volume] for t, _, volume in points],
    }
