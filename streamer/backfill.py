"""One-time historical backfill of hourly price and volume from CoinGecko.

Usage:
    uv run --env-file .env python -m streamer.backfill --coin bitcoin --days 90
"""

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from streamer.coingecko import fetch_market_chart, read_api_key

DEFAULT_OUTPUT_DIR = Path("data/raw")


def to_hourly_frame(payload: dict[str, Any]) -> pd.DataFrame:
    """Combine CoinGecko price and volume series into one table.

    Returns columns timestamp (UTC), price, volume, sorted by time with no
    duplicate timestamps.
    """
    prices = pd.DataFrame(payload["prices"], columns=["timestamp", "price"])
    volumes = pd.DataFrame(payload["total_volumes"], columns=["timestamp", "volume"])
    if prices.empty:
        raise ValueError("CoinGecko returned no price data")

    frame = prices.merge(volumes, on="timestamp", how="inner")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    return (
        frame.drop_duplicates(subset="timestamp", keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


def output_path(output_dir: Path, coin: str, days: int) -> Path:
    return output_dir / f"{coin}_hourly_{days}d.parquet"


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coin", default="bitcoin", help="CoinGecko coin id")
    parser.add_argument("--days", type=int, default=90, help="days of history (2-90 = hourly)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    payload = fetch_market_chart(args.coin, args.days, read_api_key())
    frame = to_hourly_frame(payload)

    path = output_path(args.output_dir, args.coin, args.days)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    print(f"Wrote {len(frame)} rows ({frame.timestamp.min()} to {frame.timestamp.max()}) to {path}")
    return path


if __name__ == "__main__":
    main()
