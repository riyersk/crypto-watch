import numpy as np
import pandas as pd
import pytest

from features.build import FEATURE_COLUMNS, LOOKBACK_BARS
from model import dataset
from model.labels import BULLISH, REGIMES, LabelConfig


def make_bars(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2026-01-01T01:00", periods=n, freq="1h", tz="UTC")
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    volume = 1e9 * (1 + rng.uniform(0, 0.5, n))
    return pd.DataFrame({"price": price, "volume": volume}, index=index)


def test_features_and_labels_are_aligned():
    bars = make_bars()
    config = LabelConfig(horizon_bars=6)

    features, labels = dataset.make_dataset(bars, config)

    assert list(features.columns) == FEATURE_COLUMNS
    assert features.index.equals(labels.index)
    # First week has no features; last 6 hours have no label.
    assert features.index[0] == bars.index[LOOKBACK_BARS - 1]
    assert features.index[-1] == bars.index[-1 - config.horizon_bars]


def test_each_label_matches_the_price_horizon_bars_later():
    bars = make_bars()
    config = LabelConfig(horizon_bars=6, threshold=0.01)

    _, labels = dataset.make_dataset(bars, config)

    for t in labels.index[::25]:
        position = bars.index.get_loc(t)
        future = bars.price.iloc[position + 6] / bars.price.iloc[position] - 1
        expected = 2 if future > 0.01 else 0 if future < -0.01 else 1
        assert labels.loc[t] == expected


def test_changing_prices_after_the_horizon_does_not_change_earlier_rows():
    bars = make_bars()
    changed = bars.copy()
    changed.iloc[260:, 0] *= 2.0
    # Rows up to bar 253 use features from <= 253 and a label from <= 259.
    cutoff = bars.index[253]

    features, labels = dataset.make_dataset(bars)
    changed_features, changed_labels = dataset.make_dataset(changed)

    pd.testing.assert_frame_equal(features.loc[:cutoff], changed_features.loc[:cutoff])
    pd.testing.assert_series_equal(labels.loc[:cutoff], changed_labels.loc[:cutoff])
    # ...while the row whose horizon reaches bar 260 does change.
    assert changed_labels.loc[bars.index[254]] == BULLISH


def test_main_reports_class_balance(tmp_path, capsys):
    bars = make_bars()
    raw = pd.DataFrame(
        {"timestamp": bars.index, "price": bars.price.to_numpy(), "volume": bars.volume.to_numpy()}
    )
    path = tmp_path / "raw.parquet"
    raw.to_parquet(path, index=False)

    balance = dataset.main(["--data", str(path)])

    assert list(balance.index) == list(REGIMES)
    assert balance["share"].sum() == pytest.approx(1.0)
    assert "labeled rows" in capsys.readouterr().out
