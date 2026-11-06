"""Archive CoinGecko's recent 5-minute and hourly data before it ages out.

CoinGecko serves 5-minute granularity only for the most recent day and hourly
granularity only for the last 90 days. Each run fetches the latest window of
each and merges it into one Parquet file per UTC date:

    <archive-dir>/<granularity>/<coin>/<YYYY-MM-DD>.parquet

Runs overlap safely: rows are deduplicated by timestamp.

Usage:
    uv run --env-file .env python -m streamer.archive --coin bitcoin
"""

import argparse
import os
from pathlib import Path

import pandas as pd

from streamer.coingecko import fetch_market_chart, market_chart_to_frame, read_api_key

DEFAULT_ARCHIVE_DIR = Path("data/archive")
# Days to request per granularity. CoinGecko picks the granularity from the
# window: exactly 1 day returns 5-minute points, 2-90 days return hourly ones.
GRANULARITY_DAYS = {"5min": 1, "1h": 2}


def write_daily_partitions(frame: pd.DataFrame, coin_dir: Path) -> list[Path]:
    """Merge rows into one Parquet file per UTC date under ``coin_dir``.

    Existing files are read and combined with the new rows, so reruns and
    overlapping windows never duplicate data. Each file is written to a
    temporary name and then renamed, so a crash can't leave a half-written file.
    """
    coin_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for date, day in frame.groupby(frame.timestamp.dt.date):
        path = coin_dir / f"{date.isoformat()}.parquet"
        if path.exists():
            day = pd.concat([pd.read_parquet(path), day], ignore_index=True)
        day = (
            day.drop_duplicates(subset="timestamp", keep="last")
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        tmp = path.with_suffix(".parquet.tmp")
        day.to_parquet(tmp, index=False)
        os.replace(tmp, path)
        written.append(path)
    return written


def archive_granularity(coin: str, granularity: str, archive_dir: Path, api_key: str) -> list[Path]:
    """Fetch the latest window for one granularity and merge it into the archive."""
    payload = fetch_market_chart(coin, GRANULARITY_DAYS[granularity], api_key)
    frame = market_chart_to_frame(payload)
    paths = write_daily_partitions(frame, archive_dir / granularity / coin)
    print(
        f"{granularity}: archived {len(frame)} points "
        f"({frame.timestamp.min()} to {frame.timestamp.max()}) "
        f"into {', '.join(p.name for p in paths)}"
    )
    return paths


def main(argv: list[str] | None = None) -> dict[str, list[Path]]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coin", default="bitcoin", help="CoinGecko coin id")
    parser.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR)
    parser.add_argument(
        "--granularity",
        choices=sorted(GRANULARITY_DAYS),
        action="append",
        help="archive only these granularities (default: all)",
    )
    args = parser.parse_args(argv)

    api_key = read_api_key()
    return {
        granularity: archive_granularity(args.coin, granularity, args.archive_dir, api_key)
        for granularity in args.granularity or GRANULARITY_DAYS
    }


if __name__ == "__main__":
    main()
