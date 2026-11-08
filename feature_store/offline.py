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

SOURCE = "coingecko"


def hourly_points(
    root: Path, coin: str = "bitcoin", as_of: pd.Timestamp | None = None
) -> pd.DataFrame:
    """One observation per hour: the hourly series, filled in from the 5-minute series.

    CoinGecko's 5-minute and hourly series hold identical prices and volumes at
    the same timestamps (checked on 24 shared hours, 2026-11-06), so the
    5-minute point at the top of each hour stands in for an hourly point that
    hasn't been archived yet. That makes the newest hour available from the
    5-minute poll. Where both series have a point, the hourly one is used.
    Other 5-minute points are ignored, so bars never depend on intra-hour data.
    """
    hourly = read_raw(root, RawSeries(SOURCE, "1h", coin), as_of=as_of)
    five_min = read_raw(root, RawSeries(SOURCE, "5min", coin), as_of=as_of)
    on_the_hour = five_min[five_min.timestamp == five_min.timestamp.dt.floor("h")]
    missing = on_the_hour[~on_the_hour.timestamp.isin(hourly.timestamp)]
    if missing.empty:
        return hourly
    return pd.concat([hourly, missing]).sort_values("timestamp").reset_index(drop=True)


def load_bars(
    root: Path,
    coin: str = "bitcoin",
    as_of: pd.Timestamp | None = None,
    series: RawSeries | None = None,
) -> pd.DataFrame:
    """Completed hourly bars from the raw archive, using only data received by ``as_of``.

    By default bars come from ``hourly_points``; pass ``series`` to use one raw
    series alone. Without ``as_of``, everything in the archive is used.
    """
    if series is None:
        raw, name = hourly_points(root, coin, as_of), "hourly"
    else:
        raw, name = read_raw(root, series, as_of=as_of), series.granularity
    if raw.empty:
        raise ValueError(
            f"No {name} {coin} data under {root}. Sync the raw archive from S3 first (see README)."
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
