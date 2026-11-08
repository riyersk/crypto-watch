import numpy as np
import pandas as pd
import pytest

from model.labels import (
    BEARISH,
    BULLISH,
    FLAT,
    REGIMES,
    LabelConfig,
    class_balance,
    forward_return,
    make_labels,
    regime_from_return,
)


def close(values) -> pd.Series:
    index = pd.date_range("2026-01-01T01:00", periods=len(values), freq="1h", tz="UTC")
    return pd.Series(values, index=index, dtype=float)


def test_forward_return_matches_hand_calculation():
    result = forward_return(close([100, 102, 105]), horizon_bars=2)

    assert result.iloc[0] == pytest.approx(0.05)
    assert result.iloc[1:].isna().all()


def test_labels_use_threshold_with_flat_boundaries():
    # 1-bar horizon so each label compares a bar with the next one. A 25%
    # threshold keeps the boundary returns exact in floating point.
    prices = close([100, 150, 112.5, 50, 50, 62.5])
    config = LabelConfig(horizon_bars=1, threshold=0.25)

    labels = make_labels(prices, config)

    # +50% bullish, -25% exactly flat, -56% bearish, 0% flat, +25% exactly flat
    assert labels.tolist() == [BULLISH, FLAT, BEARISH, FLAT, FLAT]


def test_most_recent_bars_have_no_label():
    prices = close(np.linspace(100, 110, 20))

    labels = make_labels(prices, LabelConfig(horizon_bars=6))

    assert len(labels) == 20 - 6
    assert labels.index[-1] == prices.index[-7]


def test_horizon_and_threshold_are_configurable():
    prices = close([100, 100.5, 100.6, 103])  # +0.5%, +0.1%, +2.4% per bar

    loose = make_labels(prices, LabelConfig(horizon_bars=1, threshold=0.01))
    tight = make_labels(prices, LabelConfig(horizon_bars=1, threshold=0.004))
    longer = make_labels(prices, LabelConfig(horizon_bars=3, threshold=0.01))

    assert loose.tolist() == [FLAT, FLAT, BULLISH]
    assert tight.tolist() == [BULLISH, FLAT, BULLISH]
    assert longer.tolist() == [BULLISH]


def test_label_depends_only_on_the_bar_exactly_horizon_ahead():
    prices = close(np.full(20, 100.0))
    config = LabelConfig(horizon_bars=6, threshold=0.01)
    baseline = make_labels(prices, config)

    moved_at_horizon = prices.copy()
    moved_at_horizon.iloc[6] = 105.0
    moved_after = prices.copy()
    moved_after.iloc[7] = 105.0

    assert make_labels(moved_at_horizon, config).iloc[0] == BULLISH
    assert make_labels(moved_after, config).iloc[0] == baseline.iloc[0] == FLAT


def test_bars_before_a_gap_have_no_label():
    prices = close(np.full(20, 100.0))
    prices.iloc[10] = np.nan

    labels = make_labels(prices, LabelConfig(horizon_bars=6))

    assert prices.index[4] not in labels.index  # its horizon bar is missing


def test_class_balance_counts_every_regime():
    labels = pd.Series([BULLISH, BULLISH, FLAT, BULLISH])

    balance = class_balance(labels)

    assert list(balance.index) == list(REGIMES)
    assert balance["count"].tolist() == [0, 1, 3]
    assert balance["share"].sum() == pytest.approx(1.0)


def test_regime_from_return_uses_strict_thresholds():
    returns = pd.Series([0.5, 0.25, 0.0, -0.25, -0.5])

    regimes = regime_from_return(returns, threshold=0.25)

    assert regimes.tolist() == [BULLISH, FLAT, FLAT, FLAT, BEARISH]
