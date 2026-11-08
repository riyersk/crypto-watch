"""Live streamer: poll CoinGecko every 5 minutes and keep the feature store current.

Each run (a systemd timer starts one every 5 minutes):

1. Fetches the last day of 5-minute data into the raw archive (1 call). Every
   fetch overlaps the previous one, so gaps shorter than a day fill themselves.
2. Fetches hourly data when the hourly series is 12 or more hours behind:
   normally 2 days, twice a day; after a longer outage, enough days to cover
   the gap in one call (CoinGecko keeps 90).
3. When a new hour has completed, writes the latest feature window to the
   online store (skipped when no Redis URL is configured).

The newest hour comes from the 5-minute series's on-the-hour point (see
``feature_store.offline.hourly_points``), so features are current within one
poll of the hour closing. About 8,700 API calls a month.

Usage:
    uv run --env-file .env python -m streamer.live --coin bitcoin
"""

import argparse
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from feature_store.materialize import materialize
from feature_store.online import OnlineWindow, RedisOnlineStore
from streamer.archive import DEFAULT_ROOT, SOURCE, archive_granularity
from streamer.coingecko import read_api_key
from streamer.raw import RawSeries, read_raw

HOURLY_REFRESH = pd.Timedelta(hours=12)
MAX_HOURLY_DAYS = 90  # CoinGecko's free hourly history


@dataclass
class RunResult:
    hourly_days: int | None = None  # days of hourly data fetched, if any
    window: OnlineWindow | None = None
    window_written: bool = False
    notes: list[str] = field(default_factory=list)


def latest_hourly(root: Path, coin: str, now: pd.Timestamp) -> pd.Timestamp | None:
    """Newest point in the archived hourly series (only CoinGecko's 90-day window is read)."""
    start = now - pd.Timedelta(days=MAX_HOURLY_DAYS + 1)
    data = read_raw(root, RawSeries(SOURCE, "1h", coin), start=start)
    return None if data.empty else data.timestamp.iloc[-1]


def hourly_days_needed(latest: pd.Timestamp | None, now: pd.Timestamp) -> int | None:
    """Days of hourly history to request, or None if the hourly series is recent enough."""
    if latest is None:
        return MAX_HOURLY_DAYS
    behind = now - latest
    if behind < HOURLY_REFRESH:
        return None
    days = math.ceil(behind / pd.Timedelta(days=1)) + 1  # +1 day of overlap
    return min(max(days, 2), MAX_HOURLY_DAYS)


def needs_new_window(store: RedisOnlineStore, coin: str, now: pd.Timestamp) -> bool:
    """True unless the stored window already ends at the most recently completed hour."""
    stored = store.read(coin)
    return stored is None or stored.bar_time < now.floor("h")


def run_once(
    coin: str,
    root: Path,
    api_key: str,
    store: RedisOnlineStore | None = None,
    now: pd.Timestamp | None = None,
) -> RunResult:
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    result = RunResult()

    archive_granularity(coin, "5min", root, api_key, now=now)

    latest = latest_hourly(root, coin, now)
    result.hourly_days = hourly_days_needed(latest, now)
    if result.hourly_days is not None:
        if latest is not None and now - latest > pd.Timedelta(days=MAX_HOURLY_DAYS):
            result.notes.append(
                f"hourly data before {now - pd.Timedelta(days=MAX_HOURLY_DAYS)} "
                "is no longer available from CoinGecko; that gap stays"
            )
        archive_granularity(coin, "1h", root, api_key, now=now, days=result.hourly_days)

    if store is not None and needs_new_window(store, coin, now):
        result.window, result.window_written = materialize(store, root, coin, as_of=now, now=now)
        if result.window is None:
            result.notes.append("no complete feature window ends at the newest hour")
    return result


def main(argv: list[str] | None = None) -> RunResult:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coin", default="bitcoin", help="CoinGecko coin id")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="raw archive root")
    parser.add_argument(
        "--redis-url",
        default=os.environ.get("REDIS_URL"),
        help="online store (default: $REDIS_URL; skipped if unset)",
    )
    args = parser.parse_args(argv)

    store = RedisOnlineStore.from_url(args.redis_url) if args.redis_url else None
    result = run_once(args.coin, args.root, read_api_key(), store)

    for note in result.notes:
        print(f"warning: {note}")
    if store is None:
        print("online store: skipped (no REDIS_URL)")
    elif result.window is None:
        print("online store: unchanged")  # already current, or see the warning above
    else:
        state = "stored" if result.window_written else "kept newer stored"
        print(f"online store: {state} window ending {result.window.bar_time}")
    return result


if __name__ == "__main__":
    main()
