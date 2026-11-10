"""Live features for /predict: the latest window from the online store, and its freshness.

The API keeps the newest window in memory (``WindowCache``) and refreshes it
from Redis in the background every few seconds, so requests never wait on
Redis. The window only changes once an hour, so a slow or unreachable Redis
doesn't change what users get: the API keeps serving the last window until
it's stale (``DEFAULT_MAX_AGE``), then refuses with 503 as before.
"""

import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import redis

from app.predictor import Predictor
from feature_store.online import OnlineWindow, RedisOnlineStore

logger = logging.getLogger(__name__)

REDIS_URL_ENV = "REDIS_URL"
COIN_ENV = "COIN"
MAX_AGE_ENV = "FEATURE_MAX_AGE_MINUTES"
REFRESH_ENV = "WINDOW_REFRESH_SECONDS"
# A new hour's window reaches the API within this long of the streamer writing it.
DEFAULT_REFRESH_SECONDS = 10.0
DEFAULT_COIN = "bitcoin"
# The streamer writes the window for hour H within minutes of H closing, and
# the next window an hour later. 75 minutes covers that plus a late run;
# anything older means the streamer has stopped.
DEFAULT_MAX_AGE = pd.Timedelta(minutes=75)

Status = Literal["fresh", "stale", "missing", "unavailable", "not_configured"]
REASONS: dict[Status, str] = {
    "stale": "Live features are stale",
    "missing": "No live features stored yet",
    "unavailable": "Online feature store is unavailable",
    "not_configured": "Online feature store is not configured (set REDIS_URL)",
}


class LiveFeaturesError(Exception):
    """Live features can't be used; the message says why."""


@dataclass(frozen=True)
class Freshness:
    status: Status
    window: OnlineWindow | None = None
    age: pd.Timedelta | None = None

    @property
    def reason(self) -> str:
        if self.status == "stale" and self.window is not None:
            return (
                f"{REASONS['stale']}: newest hour {self.window.bar_time.isoformat()} "
                f"closed {self.age.total_seconds() / 60:.0f} minutes ago"
            )
        return REASONS.get(self.status, "")


def store_from_env() -> RedisOnlineStore | None:
    url = os.environ.get(REDIS_URL_ENV)
    return RedisOnlineStore.from_url(url) if url else None


def coin_from_env() -> str:
    return os.environ.get(COIN_ENV, DEFAULT_COIN)


def max_age_from_env() -> pd.Timedelta:
    minutes = os.environ.get(MAX_AGE_ENV)
    return pd.Timedelta(minutes=float(minutes)) if minutes else DEFAULT_MAX_AGE


def check_freshness(
    store: RedisOnlineStore | None, coin: str, now: pd.Timestamp, max_age: pd.Timedelta
) -> Freshness:
    """Read the stored window and classify it; never raises."""
    if store is None:
        return Freshness("not_configured")
    try:
        window = store.read(coin)
    except (redis.RedisError, ValueError, KeyError) as err:
        logger.warning("Online store read failed: %s", err)
        return Freshness("unavailable")
    if window is None:
        return Freshness("missing")
    age = window.age(now)
    return Freshness("fresh" if age <= max_age else "stale", window, age)


StoreStatus = Literal["ok", "missing", "unavailable", "not_configured"]


def refresh_from_env() -> float:
    """Seconds between background refreshes; 0 reads Redis on every request (tests)."""
    value = os.environ.get(REFRESH_ENV)
    return float(value) if value else DEFAULT_REFRESH_SECONDS


class WindowCache:
    """The newest window, in memory, refreshed from Redis by ``refresh`` (a background loop).

    Requests read only the memory copy. A failed refresh keeps the copy: it's
    still exactly what Redis would return until the next hour's window arrives,
    and its age decides freshness as before. ``store_status`` says how the
    last refresh went, for /health and the ``online_store_up`` metric.
    """

    def __init__(
        self,
        store: RedisOnlineStore | None,
        coin: str,
        refresh_seconds: float = DEFAULT_REFRESH_SECONDS,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.store = store
        self.coin = coin
        self.refresh_seconds = refresh_seconds
        self.window: OnlineWindow | None = None
        self.store_status: StoreStatus = "not_configured" if store is None else "unavailable"
        self._checked_at: float | None = None
        self._monotonic = monotonic
        self._lock = threading.Lock()

    def refresh(self) -> StoreStatus:
        """Read the window from Redis; on failure keep the one in memory. Never raises."""
        if self.store is None:
            return "not_configured"
        try:
            window = self.store.read(self.coin)
        except (redis.RedisError, ValueError, KeyError) as err:
            if self.store_status != "unavailable":
                logger.warning("Online store unreachable, serving the window in memory: %s", err)
            status: StoreStatus = "unavailable"
        else:
            status = "ok" if window is not None else "missing"
            if window is not None:
                with self._lock:
                    self.window = window
        self.store_status = status
        self._checked_at = self._monotonic()
        return status

    def tick(self) -> str:
        return self.refresh()

    def checked_seconds_ago(self) -> float | None:
        return None if self._checked_at is None else self._monotonic() - self._checked_at

    def freshness(self, now: pd.Timestamp, max_age: pd.Timedelta) -> Freshness:
        """The window in memory and how fresh it is; reads Redis only before the first refresh."""
        if self.store is None:
            return Freshness("not_configured")
        if self._checked_at is None or self.refresh_seconds <= 0:
            self.refresh()
        with self._lock:
            window = self.window
        if window is None:
            return Freshness("missing" if self.store_status == "missing" else "unavailable")
        age = window.age(now)
        return Freshness("fresh" if age <= max_age else "stale", window, age)


def model_input(window: OnlineWindow, predictor: Predictor) -> np.ndarray:
    """The newest ``seq_len`` rows of the stored window, in the model's input format."""
    if list(window.feature_columns) != list(predictor.feature_columns):
        raise LiveFeaturesError(
            "Stored features don't match the model's feature columns: "
            f"{list(window.feature_columns)} vs {predictor.feature_columns}"
        )
    if len(window.values) < predictor.seq_len:
        raise LiveFeaturesError(
            f"Stored window has {len(window.values)} hours; the model needs {predictor.seq_len}"
        )
    return window.values[-predictor.seq_len :].astype(np.float32)


def outcomes(window: OnlineWindow | None) -> dict[pd.Timestamp, float]:
    """The actual 6-hour return after each hour, from the live window, where it's known.

    ``return_6h`` at hour T is the return from T-6 to T, so the outcome of a
    prediction made at hour H is ``return_6h`` at H+6: the window's 24 hours
    give outcomes for predictions up to 18 hours old. Older ones need the raw
    archive (``model.accuracy`` on the ops instance).
    """
    if window is None or "return_6h" not in window.feature_columns:
        return {}
    column = list(window.feature_columns).index("return_6h")
    hours = pd.date_range(end=window.bar_time, periods=len(window.values), freq="h")
    return {
        hour - pd.Timedelta(hours=6): float(value)
        for hour, value in zip(hours, window.values[:, column], strict=True)
    }
