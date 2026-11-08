"""Online side of the feature store: the latest feature window per coin, in Redis.

Each coin has one key holding a JSON document with the window's raw (unscaled)
feature rows, oldest first, the close time of its newest hour (``bar_time``)
and when it was written. Values are stored as float64 and JSON round-trips them
exactly, so a window read back is identical to the one computed offline.
"""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import redis

KEY_PREFIX = "crypto-watch:features:window"


@dataclass(frozen=True)
class OnlineWindow:
    """Consecutive hourly feature rows for one coin, ending at ``bar_time``."""

    coin: str
    bar_time: pd.Timestamp
    feature_columns: tuple[str, ...]
    values: np.ndarray  # shape (hours, len(feature_columns)), oldest row first
    written_at: pd.Timestamp

    def __post_init__(self) -> None:
        if self.values.ndim != 2 or self.values.shape[1] != len(self.feature_columns):
            raise ValueError(
                f"values must have shape (hours, {len(self.feature_columns)}), "
                f"got {self.values.shape}"
            )

    def age(self, now: pd.Timestamp) -> pd.Timedelta:
        """How long ago the newest hour in the window closed."""
        return now - self.bar_time

    def to_json(self) -> str:
        return json.dumps(
            {
                "coin": self.coin,
                "bar_time": self.bar_time.isoformat(),
                "written_at": self.written_at.isoformat(),
                "feature_columns": list(self.feature_columns),
                "values": self.values.tolist(),
            },
            allow_nan=False,  # features never contain NaN; fail loudly if one slips in
        )

    @classmethod
    def from_json(cls, text: str | bytes) -> "OnlineWindow":
        data = json.loads(text)
        return cls(
            coin=data["coin"],
            bar_time=_utc(data["bar_time"]),
            feature_columns=tuple(data["feature_columns"]),
            values=np.asarray(data["values"], dtype=np.float64),
            written_at=_utc(data["written_at"]),
        )


class RedisOnlineStore:
    """Latest feature window per coin."""

    def __init__(self, client: redis.Redis, prefix: str = KEY_PREFIX) -> None:
        self.client = client
        self.prefix = prefix

    @classmethod
    def from_url(cls, url: str, timeout_seconds: float = 5.0) -> "RedisOnlineStore":
        """Connect lazily; a down or unreachable Redis fails within ``timeout_seconds``."""
        return cls(
            redis.Redis.from_url(
                url, socket_timeout=timeout_seconds, socket_connect_timeout=timeout_seconds
            )
        )

    def key(self, coin: str) -> str:
        return f"{self.prefix}:{coin}"

    def read(self, coin: str) -> OnlineWindow | None:
        text = self.client.get(self.key(coin))
        return None if text is None else OnlineWindow.from_json(text)

    def write(self, window: OnlineWindow) -> bool:
        """Store ``window`` unless a window ending at a later hour is already stored.

        A window for the same hour replaces the stored one (its data may have
        been revised). Returns whether the window was written. The check and
        the write happen in one transaction, so concurrent writers can't
        replace a newer window with an older one.
        """
        key = self.key(window.coin)

        def update(pipe: redis.client.Pipeline) -> bool:
            current = pipe.get(key)
            if current is not None and OnlineWindow.from_json(current).bar_time > window.bar_time:
                return False
            pipe.multi()
            pipe.set(key, window.to_json())
            return True

        return self.client.transaction(update, key, value_from_callable=True)


def _utc(value: str) -> pd.Timestamp:
    return pd.Timestamp(value).tz_convert("UTC")
