"""Technical indicators on an hourly series.

Every function is causal: the value at time t uses only data at or before t.
Values that don't have enough history yet are NaN.
"""

import numpy as np
import pandas as pd


def pct_return(close: pd.Series, periods: int) -> pd.Series:
    """Fractional change over ``periods`` bars (0.01 = +1%)."""
    return close.pct_change(periods=periods, fill_method=None)


def rolling_volatility(close: pd.Series, window: int) -> pd.Series:
    """Standard deviation of 1-bar log returns over the last ``window`` bars."""
    log_returns = np.log(close / close.shift(1))
    return log_returns.rolling(window, min_periods=window).std()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index, 0-100.

    100 when there were only gains, 0 when only losses, 50 when flat.
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    value = 100 - 100 / (1 + avg_gain / avg_loss)
    value = value.where(avg_loss != 0, 100.0)
    value = value.where((avg_gain != 0) | (avg_loss != 0), 50.0)
    return value.where(avg_gain.notna() & avg_loss.notna())


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series]:
    """MACD line (fast EMA - slow EMA) and its signal line (EMA of the MACD line)."""
    ema_fast = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    line = ema_fast - ema_slow
    signal_line = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return line, signal_line


def rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    """How many standard deviations the value is from its trailing mean.

    0 when the window has no variation.
    """
    mean = series.rolling(window, min_periods=window).mean()
    std = series.rolling(window, min_periods=window).std()
    z = (series - mean) / std
    return z.where(std > 0, 0.0).where(mean.notna())
