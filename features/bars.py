"""Turn raw price observations into completed hourly bars."""

import pandas as pd

BAR = pd.Timedelta(hours=1)
# Short outages are filled with the last known value; longer gaps stay missing
# so features that span them are dropped rather than computed on stale data.
MAX_FILLED_BARS = 2


def to_hourly_bars(raw: pd.DataFrame, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Resample observations to hourly bars labeled by their closing time.

    ``raw`` has columns timestamp (UTC), price, volume. Each bar holds the last
    observation in (t - 1h, t]. Only completed bars are kept: a bar closing
    after ``as_of`` (default: the latest observation) is still in progress and
    is dropped, so training and serving both see finished hours only.
    """
    if raw.empty:
        return pd.DataFrame(columns=["price", "volume"], index=pd.DatetimeIndex([], tz="UTC"))

    as_of = as_of if as_of is not None else raw.timestamp.max()
    bars = (
        raw.set_index("timestamp")[["price", "volume"]]
        .sort_index()
        .resample(BAR, label="right", closed="right")
        .last()
    )
    bars = bars[bars.index <= as_of]
    return bars.ffill(limit=MAX_FILLED_BARS)
