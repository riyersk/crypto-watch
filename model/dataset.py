"""Line features and labels up into a training dataset.

Report the class balance of the backfill:
    uv run python -m model.dataset
"""

import argparse
from pathlib import Path

import pandas as pd

from features.bars import to_hourly_bars
from features.build import FEATURE_COLUMNS, build_features
from model.labels import LabelConfig, class_balance, make_labels

DEFAULT_DATA = Path("data/raw/bitcoin_hourly_90d.parquet")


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


def main(argv: list[str] | None = None) -> pd.DataFrame:
    defaults = LabelConfig()
    parser = argparse.ArgumentParser(description="Show dataset size and class balance.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--horizon", type=int, default=defaults.horizon_bars, help="hours")
    parser.add_argument("--threshold", type=float, default=defaults.threshold, help="0.01 = 1%%")
    args = parser.parse_args(argv)

    features, labels = make_dataset(load_bars(args.data), LabelConfig(args.horizon, args.threshold))
    balance = class_balance(labels)

    print(f"{len(labels)} labeled rows, {labels.index.min()} to {labels.index.max()}")
    print(f"{len(features.columns)} features: {', '.join(features.columns)}")
    print(balance.to_string(formatters={"share": "{:.1%}".format}))
    return balance


if __name__ == "__main__":
    main()
