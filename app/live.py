"""Live features for /predict: the latest window from the online store, and its freshness."""

import logging
import os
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
