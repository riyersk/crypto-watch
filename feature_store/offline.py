"""Offline side of the feature store: features as they were known at any time.

Everything is computed from the raw archive, so with ``as_of`` a training set,
a backtest or a past online window can be rebuilt exactly, unaffected by data
that arrived later.

Features are always computed from the start of the series. MACD and RSI are
exponential averages that depend on all earlier prices, so computing them from
a shorter history would give slightly different values than training saw.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from feature_store import WINDOW_BARS
from features.bars import BAR, to_hourly_bars
from features.build import FEATURE_COLUMNS, build_features
from streamer.raw import RawSeries, read_raw

# The raw series training and serving read by default.
SOURCE, GRANULARITY = "coingecko", "1h"


def default_series(coin: str) -> RawSeries:
    return RawSeries(SOURCE, GRANULARITY, coin)


def load_bars(
    root: Path,
    coin: str = "bitcoin",
    as_of: pd.Timestamp | None = None,
    series: RawSeries | None = None,
) -> pd.DataFrame:
    """Completed hourly bars from the raw archive, using only data received by ``as_of``.

    Without ``as_of``, everything in the archive is used.
    """
    series = series or default_series(coin)
    raw = read_raw(root, series, as_of=as_of)
    if raw.empty:
        raise ValueError(
            f"No {series.granularity} {coin} data under {root}. Sync the raw archive from S3 "
            "first (see README)."
        )
    return to_hourly_bars(raw[["timestamp", "price", "volume"]], as_of=as_of)


def feature_frame(
    root: Path,
    coin: str = "bitcoin",
    as_of: pd.Timestamp | None = None,
    series: RawSeries | None = None,
) -> pd.DataFrame:
    """FEATURE_COLUMNS for every completed hour with a full lookback, as known at ``as_of``."""
    return build_features(load_bars(root, coin, as_of, series))[FEATURE_COLUMNS]


def window_ending_at(
    features: pd.DataFrame, end: pd.Timestamp, length: int = WINDOW_BARS
) -> np.ndarray | None:
    """The ``length`` consecutive hourly feature rows ending at ``end``, oldest first.

    Returns None if any of those hours is missing, the same rule
    ``model.sequences.make_windows`` uses for training windows.
    """
    hours = pd.date_range(end=end, periods=length, freq=BAR)
    if not hours.isin(features.index).all():
        return None
    return features.loc[hours, FEATURE_COLUMNS].to_numpy(dtype=np.float64)
