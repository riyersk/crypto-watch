"""Assemble the model's feature table from hourly bars."""

import pandas as pd

from features.indicators import macd, pct_return, rolling_volatility, rolling_zscore, rsi

FEATURE_COLUMNS = [
    "return_1h",
    "return_6h",
    "volatility_24h",
    "rsi_14",
    "macd",
    "macd_signal",
    "volume_zscore",
]

VOLUME_ZSCORE_WINDOW = 7 * 24  # one week of hourly bars
# The longest history any feature needs. A row is only used when every bar in
# this window is present, so warm-up periods and data gaps never produce NaNs
# or features computed from stale averages.
LOOKBACK_BARS = VOLUME_ZSCORE_WINDOW


def build_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Compute FEATURE_COLUMNS for each hourly bar with enough clean history.

    ``bars`` has a UTC DatetimeIndex (bar close times) and columns price,
    volume (CoinGecko's rolling 24h volume). Rows without a complete lookback
    window are dropped.
    """
    close, volume = bars.price, bars.volume
    macd_line, macd_signal = macd(close)

    features = pd.DataFrame(
        {
            "return_1h": pct_return(close, 1),
            "return_6h": pct_return(close, 6),
            "volatility_24h": rolling_volatility(close, 24),
            "rsi_14": rsi(close, 14),
            # MACD is in dollars and grows with the price level; dividing by
            # price keeps it comparable across months.
            "macd": macd_line / close,
            "macd_signal": macd_signal / close,
            "volume_zscore": rolling_zscore(volume, VOLUME_ZSCORE_WINDOW),
        },
        index=bars.index,
    )

    present = (close.notna() & volume.notna()).astype(int)
    full_history = present.rolling(LOOKBACK_BARS, min_periods=LOOKBACK_BARS).min() == 1
    return features[full_history].dropna()
