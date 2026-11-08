"""Write the latest feature window for a coin to the online store.

The window is computed by the offline feature store from the raw archive, so
serving gets exactly the features training would compute for the same hour.

    uv run python -m feature_store.materialize --coin bitcoin
    uv run python -m feature_store.materialize --as-of 2026-11-05T14:05Z  # as known then
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from feature_store import WINDOW_BARS
from feature_store.offline import load_bars, window_ending_at
from feature_store.online import OnlineWindow, RedisOnlineStore
from features.build import FEATURE_COLUMNS, build_features
from model.dataset import DEFAULT_RAW_ROOT, utc_timestamp
from streamer.raw import RawSeries

DEFAULT_REDIS_URL = "redis://localhost:6379/0"


def compute_window(
    root: Path,
    coin: str = "bitcoin",
    as_of: pd.Timestamp | None = None,
    length: int = WINDOW_BARS,
    series: RawSeries | None = None,
    now: pd.Timestamp | None = None,
) -> OnlineWindow | None:
    """The window ending at the newest completed hour, as known at ``as_of``.

    Returns None when that hour doesn't have ``length`` consecutive hours of
    features behind it, for example within a week after an outage longer than
    the bars fill. An older window is never substituted: serving should see
    that the features are not current.
    """
    bars = load_bars(root, coin, as_of, series)
    features = build_features(bars)
    end = bars.index[-1]
    values = window_ending_at(features, end, length)
    if values is None:
        return None
    return OnlineWindow(
        coin=coin,
        bar_time=end,
        feature_columns=tuple(FEATURE_COLUMNS),
        values=values,
        written_at=now if now is not None else pd.Timestamp.now(tz="UTC"),
    )


def materialize(
    store: RedisOnlineStore,
    root: Path,
    coin: str = "bitcoin",
    as_of: pd.Timestamp | None = None,
    length: int = WINDOW_BARS,
    now: pd.Timestamp | None = None,
) -> tuple[OnlineWindow | None, bool]:
    """Compute the latest window and write it. Returns the window and whether it was stored."""
    window = compute_window(root, coin, as_of, length, now=now)
    if window is None:
        return None, False
    return window, store.write(window)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the latest feature window to Redis.")
    parser.add_argument("--coin", default="bitcoin")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument(
        "--redis-url",
        default=os.environ.get("REDIS_URL", DEFAULT_REDIS_URL),
        help="default: $REDIS_URL or " + DEFAULT_REDIS_URL,
    )
    parser.add_argument("--as-of", type=utc_timestamp, help="use only data received by then")
    parser.add_argument("--length", type=int, default=WINDOW_BARS, help="hours per window")
    args = parser.parse_args(argv)

    store = RedisOnlineStore.from_url(args.redis_url)
    window, written = materialize(store, args.raw_root, args.coin, args.as_of, args.length)
    if window is None:
        print(f"No complete {args.length}-hour window for {args.coin}", file=sys.stderr)
        return 1
    if written:
        print(f"Stored {args.coin} window ending {window.bar_time}")
    else:
        print(f"Kept the stored {args.coin} window: it ends after {window.bar_time}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
