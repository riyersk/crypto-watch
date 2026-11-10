"""Follow Crypto Watch: the running return of acting on production's predictions.

The rule (``app.follow``): start in cash; at the first logged production
prediction and every 6 hours after, buy Bitcoin on bullish, sell on bearish,
do nothing on flat, paying a fee on each trade. Hourly prices come from the
raw archive, so the value moves with Bitcoin's price every hour it's held.

Runs hourly on the ops instance, after ``model.accuracy`` (same unit):

    uv run python -m model.follow --root /var/lib/crypto-watch/raw

Each run picks up where the stored total left off, so the prediction log's
14-day retention doesn't matter as long as the job keeps running. The first
run starts from the oldest prediction in the log; deleting the key restarts
the total from whatever the log still holds.

Needs REDIS_URL (the prediction log and the stored total) and a local raw archive.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from app import follow
from app.follow import CHECK_EVERY, FEE, FollowState
from app.live import store_from_env
from app.predictions import PredictionLog, PredictionRecord
from feature_store.offline import load_bars

HOUR = pd.Timedelta(hours=1)


def said(record: PredictionRecord | None) -> str | None:
    """The regime a logged hour predicted; None if it wasn't logged or failed."""
    probabilities = record.score.probabilities if record else None
    return max(probabilities, key=probabilities.get) if probabilities else None


def advance(
    state: FollowState | None,
    records: list[PredictionRecord],
    close: pd.Series,
    fee: float = FEE,
) -> FollowState | None:
    """Move the total forward through every hour with a known price.

    The check at a 6-hour mark is applied together with the price move out of
    that hour, so running hourly or all at once gives the same result. Hours
    without a price (archive gaps) carry the last known price forward: the
    move shows up when prices resume. A check hour with no logged prediction
    keeps the position.
    """
    if state is None:
        if not records:
            return None
        start = min(r.bar_time for r in records)
        state = FollowState(start, start, 1.0, False, 0, 0, fee)

    known = close.dropna()
    known = known[known.index >= state.start]
    if known.empty or known.index[0] > state.start:
        return state  # no price for the start hour yet
    hours = pd.date_range(state.start, known.index[-1], freq=HOUR)
    prices = known.reindex(hours).ffill()
    by_hour = {r.bar_time: r for r in records}

    value, holding = state.value, state.holding
    checks, trades = state.checks, state.trades
    hour = state.through
    while hour + HOUR <= hours[-1]:
        if (hour - state.start) % CHECK_EVERY == pd.Timedelta(0):
            checks += 1
            regime = said(by_hour.get(hour))
            if regime == "bullish" and not holding:
                value, holding, trades = value * (1 - state.fee), True, trades + 1
            elif regime == "bearish" and holding:
                value, holding, trades = value * (1 - state.fee), False, trades + 1
        if holding:
            value *= prices[hour + HOUR] / prices[hour]
        hour += HOUR
    return FollowState(state.start, hour, value, holding, checks, trades, state.fee)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coin", default="bitcoin")
    parser.add_argument("--root", type=Path, required=True, help="raw archive")
    args = parser.parse_args(argv)

    store = store_from_env()
    if store is None:
        print("REDIS_URL is not set", file=sys.stderr)
        return 1
    client = store.client
    records = PredictionLog(client).read(args.coin)
    close = load_bars(args.root, args.coin)["price"]
    state = advance(follow.read(client, args.coin), records, close)
    if state is None:
        print("No production predictions logged yet")
        return 0
    follow.write(client, args.coin, state)
    print(state.to_json())
    return 0


if __name__ == "__main__":
    sys.exit(main())
