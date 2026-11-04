import numpy as np
import pandas as pd
import pytest

from features.indicators import macd, pct_return, rolling_volatility, rolling_zscore, rsi


def series(values) -> pd.Series:
    return pd.Series(values, dtype=float)


def test_pct_return_matches_hand_calculation():
    result = pct_return(series([100, 110, 121]), periods=1)

    assert np.isnan(result.iloc[0])
    assert result.iloc[1:].tolist() == pytest.approx([0.10, 0.10])


def test_pct_return_over_several_periods():
    result = pct_return(series([100, 105, 120]), periods=2)

    assert result.iloc[2] == pytest.approx(0.20)


def test_volatility_is_zero_for_constant_growth_and_nan_during_warm_up():
    # Constant 1% growth -> identical log returns -> zero spread.
    close = series(100 * 1.01 ** np.arange(30))

    result = rolling_volatility(close, window=24)

    assert result.iloc[:24].isna().all()  # needs 24 returns, the first exists at index 1
    assert result.iloc[24:].tolist() == pytest.approx([0.0] * 6, abs=1e-12)


def test_rsi_extremes_and_flat():
    up = rsi(series(range(1, 40)))
    down = rsi(series(range(40, 1, -1)))
    flat = rsi(series([5.0] * 40))

    assert up.iloc[:14].isna().all()
    assert up.iloc[14:].tolist() == pytest.approx([100.0] * len(up.iloc[14:]))
    assert down.iloc[14:].tolist() == pytest.approx([0.0] * len(down.iloc[14:]))
    assert flat.iloc[14:].tolist() == pytest.approx([50.0] * len(flat.iloc[14:]))


def test_rsi_near_50_for_balanced_moves():
    close = series(np.cumsum([1.0, -1.0] * 50) + 100)

    assert rsi(close).iloc[-1] == pytest.approx(50, abs=5)


def test_macd_is_zero_for_constant_price_and_positive_in_uptrend():
    flat_line, flat_signal = macd(series([100.0] * 60))
    up_line, up_signal = macd(series(np.linspace(100, 160, 60)))

    assert flat_line.dropna().tolist() == pytest.approx([0.0] * flat_line.notna().sum())
    assert (up_line.dropna() > 0).all()
    assert (up_signal.dropna() > 0).all()


def test_macd_warm_up_lengths():
    line, signal = macd(series(np.linspace(100, 160, 60)))

    assert line.first_valid_index() == 25  # slow EMA needs 26 bars
    assert signal.first_valid_index() == 33  # plus 9 MACD values


def test_zscore_matches_hand_calculation():
    # Window [1, 2, 3]: mean 2, std 1 -> z(3) = 1. Same for [2, 3, 4].
    result = rolling_zscore(series([1, 2, 3, 4]), window=3)

    assert result.iloc[:2].isna().all()
    assert result.iloc[2:].tolist() == pytest.approx([1.0, 1.0])


def test_zscore_is_zero_without_variation():
    result = rolling_zscore(series([7.0] * 5), window=3)

    assert result.iloc[2:].tolist() == [0.0, 0.0, 0.0]


def test_indicators_are_causal():
    rng = np.random.default_rng(0)
    close = series(100 + np.cumsum(rng.normal(size=80)))
    changed = close.copy()
    changed.iloc[60:] += 50  # change only the future

    for fn in (lambda s: rsi(s), lambda s: macd(s)[1], lambda s: rolling_volatility(s, 24)):
        pd.testing.assert_series_equal(fn(close).iloc[:60], fn(changed).iloc[:60])
