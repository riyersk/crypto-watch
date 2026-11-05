"""Market regime labels: what the price does over the next few hours.

Labels deliberately look ahead (they are the prediction target); features must
never do so. ``model.dataset`` lines the two up.
"""

from dataclasses import dataclass

import pandas as pd

# Class ids are the index in this tuple.
REGIMES = ("bearish", "flat", "bullish")
BEARISH, FLAT, BULLISH = range(len(REGIMES))


@dataclass(frozen=True)
class LabelConfig:
    """How a regime is defined.

    bullish: return over the next ``horizon_bars`` hours > +threshold
    bearish: return over the next ``horizon_bars`` hours < -threshold
    flat:    anything in between (boundaries included)
    """

    horizon_bars: int = 6
    threshold: float = 0.01


def forward_return(close: pd.Series, horizon_bars: int) -> pd.Series:
    """Return from each bar's close to the close ``horizon_bars`` bars later."""
    return close.shift(-horizon_bars) / close - 1


def regime_from_return(returns: pd.Series, threshold: float) -> pd.Series:
    """Map returns to regime ids using the same thresholds as the labels."""
    regimes = pd.Series(FLAT, index=returns.index, dtype="int64")
    regimes[returns > threshold] = BULLISH
    regimes[returns < -threshold] = BEARISH
    return regimes


def make_labels(close: pd.Series, config: LabelConfig | None = None) -> pd.Series:
    """Label each bar bearish (0), flat (1) or bullish (2).

    Bars without a price ``horizon_bars`` ahead (the most recent bars, and bars
    before a gap) have no label and are dropped.
    """
    config = config or LabelConfig()
    future = forward_return(close, config.horizon_bars).dropna()
    return regime_from_return(future, config.threshold).rename("regime")


def class_balance(labels: pd.Series) -> pd.DataFrame:
    """Count and share of each regime."""
    counts = labels.value_counts().reindex(range(len(REGIMES)), fill_value=0)
    return pd.DataFrame(
        {"count": counts.to_numpy(), "share": (counts / max(len(labels), 1)).to_numpy()},
        index=pd.Index(REGIMES, name="regime"),
    )
