"""Line features and labels up into a training dataset.

Report the class balance of the hourly data in the raw archive:
    uv run python -m model.dataset
    uv run python -m model.dataset --as-of 2026-11-05T00:00Z   # as known at that time
"""

import argparse
from pathlib import Path

import pandas as pd

from feature_store.offline import load_bars as load_archive_bars
from features.bars import to_hourly_bars
from features.build import FEATURE_COLUMNS, build_features
from model.labels import LabelConfig, class_balance, make_labels

DEFAULT_DATA = Path("data/raw/bitcoin_hourly_90d.parquet")
DEFAULT_RAW_ROOT = Path("data/raw")


def make_dataset(
    bars: pd.DataFrame, config: LabelConfig | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Pair each bar's features (data up to t) with its label (price at t + horizon).

    Only bars that have both are kept: the first week has no features yet, and
    the last ``horizon_bars`` hours have no label yet.
    """
    features = build_features(bars)
    labels = make_labels(bars.price, config)
    index = features.index.intersection(labels.index)
    return features.loc[index, FEATURE_COLUMNS], labels.loc[index]


def load_bars(path: Path) -> pd.DataFrame:
    """Read raw observations (timestamp, price, volume) and resample to hourly bars."""
    return to_hourly_bars(pd.read_parquet(path))


def load_raw_bars(
    root: Path, coin: str = "bitcoin", as_of: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Hourly bars from the raw archive, using only data received by ``as_of``.

    Without ``as_of``, everything in the archive is used. With it, the result
    is reproducible: later fetches and revisions can't change it. Reads through
    the feature store, so training and serving load data the same way.
    """
    return load_archive_bars(root, coin, as_of)


def utc_timestamp(value: str) -> pd.Timestamp:
    """Parse an ISO 8601 time that includes a timezone, as UTC."""
    return pd.Timestamp(value).tz_convert("UTC")


def add_data_arguments(parser: argparse.ArgumentParser) -> None:
    """Options choosing training data: the raw archive (default) or a single Parquet file."""
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT, help="raw archive root")
    source.add_argument("--data", type=Path, help="Parquet file with timestamp, price, volume")
    parser.add_argument(
        "--as-of",
        type=utc_timestamp,
        help="use only raw data received by this time (ISO 8601 with timezone)",
    )


def bars_from_args(args: argparse.Namespace) -> pd.DataFrame:
    if args.data is not None:
        return load_bars(args.data)
    return load_raw_bars(args.raw_root, as_of=args.as_of)


def load_training_data(
    args: argparse.Namespace, now: pd.Timestamp | None = None
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Bars for training plus a record of exactly which data they came from.

    Reading the raw archive without ``--as-of`` pins ``as_of`` to ``now``, so
    the run can be rebuilt later: data received afterwards (new hours,
    revisions, imported history) never changes what an ``as_of`` read returns.
    The record also holds the first bar, where the exponential averages behind
    MACD and RSI started; serving must start from the same bar to match.
    """
    if args.data is not None:
        bars = load_bars(args.data)
        record = {"source": "file", "path": str(args.data)}
    else:
        as_of = args.as_of if args.as_of is not None else (now or pd.Timestamp.now(tz="UTC"))
        as_of = as_of.floor("s")
        bars = load_raw_bars(args.raw_root, as_of=as_of)
        record = {
            "source": "raw_archive",
            "raw_root": str(args.raw_root),
            "as_of": as_of.isoformat(),
        }
    record |= {"first_bar": bars.index[0].isoformat(), "last_bar": bars.index[-1].isoformat()}
    return bars, record


def main(argv: list[str] | None = None) -> pd.DataFrame:
    defaults = LabelConfig()
    parser = argparse.ArgumentParser(description="Show dataset size and class balance.")
    add_data_arguments(parser)
    parser.add_argument("--horizon", type=int, default=defaults.horizon_bars, help="hours")
    parser.add_argument("--threshold", type=float, default=defaults.threshold, help="0.01 = 1%%")
    args = parser.parse_args(argv)

    features, labels = make_dataset(bars_from_args(args), LabelConfig(args.horizon, args.threshold))
    balance = class_balance(labels)

    print(f"{len(labels)} labeled rows, {labels.index.min()} to {labels.index.max()}")
    print(f"{len(features.columns)} features: {', '.join(features.columns)}")
    print(balance.to_string(formatters={"share": "{:.1%}".format}))
    return balance


if __name__ == "__main__":
    main()
