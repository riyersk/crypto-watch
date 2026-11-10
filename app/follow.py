"""The running "follow Crypto Watch" total, shared by the ops job and the API.

``model.follow`` on the ops instance replays a simple rule over production's
predictions, from the first one ever logged, and keeps the result in one Redis
key; the API serves it at ``/follow`` for the page. The rule: start in cash;
at the first prediction and every 6 hours after, buy Bitcoin if Crypto Watch
says bullish, sell if it says bearish, do nothing if it says flat. Each trade
costs ``FEE``. Checking every 6 hours gives each call the 6 hours it is about.
"""

import json
from dataclasses import dataclass

import pandas as pd
import redis

KEY_PREFIX = "crypto-watch:follow"
FEE = 0.001
CHECK_EVERY = pd.Timedelta(hours=6)


@dataclass(frozen=True)
class FollowState:
    start: pd.Timestamp  # the first production prediction
    through: pd.Timestamp  # the newest hour whose price is included
    value: float  # 1.0 is what was put in
    holding: bool  # in Bitcoin (True) or cash
    checks: int
    trades: int
    fee: float = FEE

    @property
    def change(self) -> float:
        return self.value - 1

    def to_json(self) -> str:
        return json.dumps(
            {
                "start": self.start.isoformat(),
                "through": self.through.isoformat(),
                "value": self.value,
                "holding": self.holding,
                "checks": self.checks,
                "trades": self.trades,
                "fee": self.fee,
            }
        )

    @classmethod
    def from_json(cls, text: str | bytes) -> "FollowState":
        data = json.loads(text)
        return cls(
            start=pd.Timestamp(data["start"]).tz_convert("UTC"),
            through=pd.Timestamp(data["through"]).tz_convert("UTC"),
            value=float(data["value"]),
            holding=bool(data["holding"]),
            checks=int(data["checks"]),
            trades=int(data["trades"]),
            fee=float(data["fee"]),
        )


def key(coin: str) -> str:
    return f"{KEY_PREFIX}:{coin}"


def read(client: redis.Redis, coin: str) -> FollowState | None:
    text = client.get(key(coin))
    return None if text is None else FollowState.from_json(text)


def write(client: redis.Redis, coin: str, state: FollowState) -> None:
    client.set(key(coin), state.to_json())
