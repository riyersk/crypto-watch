"""Shared test data: synthetic hourly prices written to a temporary raw archive."""

from pathlib import Path

import numpy as np
import pandas as pd

from streamer.raw import RawSeries, write_raw

SERIES = RawSeries("coingecko", "1h", "bitcoin")
FIVE_MIN = RawSeries("coingecko", "5min", "bitcoin")


def make_bars(n: int = 300, seed: int = 0, start: str = "2026-01-01T01:00") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=n, freq="1h", tz="UTC")
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    volume = 1e9 * (1 + rng.uniform(0, 0.5, n))
    return pd.DataFrame({"price": price, "volume": volume}, index=index)


def write_bars(
    root: Path,
    bars: pd.DataFrame,
    received_at: str | None = None,
    delay: str = "5min",
    series: RawSeries = SERIES,
) -> None:
    """Archive ``bars``: all received at ``received_at``, or each ``delay`` after its hour."""
    received = (
        pd.Timestamp(received_at) if received_at is not None else bars.index + pd.Timedelta(delay)
    )
    rows = pd.DataFrame(
        {
            "timestamp": bars.index,
            "price": bars.price.to_numpy(),
            "volume": bars.volume.to_numpy(),
            "received_at": received,
        }
    )
    write_raw(rows, root, series)
