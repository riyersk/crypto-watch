"""Archive CoinGecko's recent 5-minute and hourly data before it ages out.

CoinGecko serves 5-minute granularity only for the most recent day and hourly
granularity only for the last 90 days. Each run fetches the latest window of
each and merges it into the raw archive (see ``streamer.raw``), stamping every
row with when it was received. Overlapping runs add nothing but new revisions.

Usage:
    uv run --env-file .env python -m streamer.archive --coin bitcoin
"""

import argparse
from pathlib import Path

import pandas as pd

from streamer.coingecko import fetch_market_chart, market_chart_to_frame, read_api_key
from streamer.raw import RawSeries, write_raw

SOURCE = "coingecko"
DEFAULT_ROOT = Path("data/raw")
# Days to request per granularity. CoinGecko picks the granularity from the
# window: exactly 1 day returns 5-minute points, 2-90 days return hourly ones.
GRANULARITY_DAYS = {"5min": 1, "1h": 2}


def drop_live_point(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop the newest point, which CoinGecko reports at the moment of the request.

    It sits off the regular 5-minute or hourly grid. Runs overlap, so the
    following run picks the same period up as a regular grid point.
    """
    return frame.iloc[:-1]


def archive_granularity(
    coin: str,
    granularity: str,
    root: Path,
    api_key: str,
    now: pd.Timestamp | None = None,
    days: int | None = None,
) -> list[Path]:
    """Fetch the latest window for one granularity and merge it into the raw archive.

    ``days`` widens the hourly window (2-90) to fill a longer gap; by default
    the window in GRANULARITY_DAYS is used.
    """
    days = days if days is not None else GRANULARITY_DAYS[granularity]
    if granularity == "5min" and days != 1:
        raise ValueError("CoinGecko returns 5-minute data only for days=1")
    payload = fetch_market_chart(coin, days, api_key)
    received_at = now if now is not None else pd.Timestamp.now(tz="UTC")
    frame = drop_live_point(market_chart_to_frame(payload)).assign(received_at=received_at)
    paths = write_raw(frame, root, RawSeries(SOURCE, granularity, coin))
    print(
        f"{granularity}: archived {len(frame)} points "
        f"({frame.timestamp.min()} to {frame.timestamp.max()}) "
        f"into {', '.join(p.parent.name for p in paths)}"
    )
    return paths


def main(argv: list[str] | None = None) -> dict[str, list[Path]]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coin", default="bitcoin", help="CoinGecko coin id")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="raw archive root")
    parser.add_argument(
        "--granularity",
        choices=sorted(GRANULARITY_DAYS),
        action="append",
        help="archive only these granularities (default: all)",
    )
    args = parser.parse_args(argv)

    api_key = read_api_key()
    return {
        granularity: archive_granularity(args.coin, granularity, args.root, api_key)
        for granularity in args.granularity or GRANULARITY_DAYS
    }


if __name__ == "__main__":
    main()
