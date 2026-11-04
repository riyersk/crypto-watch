"""Daily archive of 5-minute price and volume data from CoinGecko.

CoinGecko only serves 5-minute granularity for the most recent day, so this
job saves it before it ages out. Each run fetches the last 24 hours and merges
it into one Parquet file per UTC date. Runs overlap safely: rows are
deduplicated by timestamp.

Usage:
    uv run --env-file .env python -m streamer.archive --coin bitcoin
"""

import argparse
import os
from pathlib import Path

import pandas as pd

from streamer.coingecko import fetch_market_chart, market_chart_to_frame, read_api_key

DEFAULT_ARCHIVE_DIR = Path("data/archive/5min")
# CoinGecko returns 5-minute points when asked for exactly 1 day.
FIVE_MINUTE_WINDOW_DAYS = 1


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


def main(argv: list[str] | None = None) -> list[Path]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coin", default="bitcoin", help="CoinGecko coin id")
    parser.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR)
    args = parser.parse_args(argv)

    payload = fetch_market_chart(args.coin, FIVE_MINUTE_WINDOW_DAYS, read_api_key())
    frame = market_chart_to_frame(payload)
    paths = write_daily_partitions(frame, args.archive_dir / args.coin)

    print(
        f"Archived {len(frame)} points ({frame.timestamp.min()} to {frame.timestamp.max()}) "
        f"into {', '.join(p.name for p in paths)}"
    )
    return paths


if __name__ == "__main__":
    main()
