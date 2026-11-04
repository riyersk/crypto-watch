import numpy as np
import pandas as pd

from features.build import FEATURE_COLUMNS, LOOKBACK_BARS, build_features


def make_bars(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2026-01-01T01:00", periods=n, freq="1h", tz="UTC")
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    volume = 1e9 * (1 + rng.uniform(0, 0.5, n))
    return pd.DataFrame({"price": price, "volume": volume}, index=index)


def test_feature_table_has_expected_columns_and_no_nans():
    features = build_features(make_bars())

    assert list(features.columns) == FEATURE_COLUMNS
    assert not features.isna().any().any()


def test_first_row_comes_after_a_full_lookback_window():
    bars = make_bars()

    features = build_features(bars)

    assert features.index[0] == bars.index[LOOKBACK_BARS - 1]
    assert len(features) == len(bars) - LOOKBACK_BARS + 1


def test_rows_affected_by_a_gap_are_dropped_until_history_is_complete_again():
    bars = make_bars(400)
    bars.iloc[200:205] = np.nan  # 5-hour outage

    features = build_features(bars)

    resumed = bars.index[204 + LOOKBACK_BARS]
    affected = (features.index >= bars.index[200]) & (features.index < resumed)
    assert not affected.any()
    assert features.index[features.index >= resumed][0] == resumed
    assert bars.index[199] in features.index  # rows before the gap are kept


def test_features_do_not_use_future_bars():
    bars = make_bars()
    changed = bars.copy()
    changed.iloc[250:, 0] *= 1.5  # change only future prices

    cutoff = bars.index[249]
    pd.testing.assert_frame_equal(
        build_features(bars).loc[:cutoff], build_features(changed).loc[:cutoff]
    )
