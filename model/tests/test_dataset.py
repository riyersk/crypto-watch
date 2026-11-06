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


def write_hourly_raw(root, bars: pd.DataFrame, received_at: str) -> None:
    from streamer.raw import RawSeries, write_raw

    rows = pd.DataFrame(
        {
            "timestamp": bars.index,
            "price": bars.price.to_numpy(),
            "volume": bars.volume.to_numpy(),
            "received_at": pd.Timestamp(received_at),
        }
    )
    write_raw(rows, root, RawSeries("coingecko", "1h", "bitcoin"))


def test_load_raw_bars_reads_hourly_data_from_the_archive(tmp_path):
    bars = make_bars(50)
    write_hourly_raw(tmp_path, bars, "2026-02-01T00:00Z")

    loaded = dataset.load_raw_bars(tmp_path)

    assert list(loaded.index) == list(bars.index)
    assert loaded.price.tolist() == pytest.approx(bars.price.tolist())


def test_load_raw_bars_as_of_ignores_later_revisions(tmp_path):
    bars = make_bars(50)
    write_hourly_raw(tmp_path, bars, "2026-02-01T00:00Z")
    revised = bars.assign(price=bars.price * 2)
    write_hourly_raw(tmp_path, revised, "2026-03-01T00:00Z")

    before = dataset.load_raw_bars(tmp_path, as_of=pd.Timestamp("2026-02-15T00:00Z"))
    latest = dataset.load_raw_bars(tmp_path)

    assert before.price.tolist() == pytest.approx(bars.price.tolist())
    assert latest.price.tolist() == pytest.approx(revised.price.tolist())


def test_load_raw_bars_explains_an_empty_archive(tmp_path):
    with pytest.raises(ValueError, match="Sync the raw archive"):
        dataset.load_raw_bars(tmp_path)


def test_main_reads_the_raw_archive_by_default(tmp_path, capsys):
    write_hourly_raw(tmp_path, make_bars(), "2026-02-01T00:00Z")

    balance = dataset.main(["--raw-root", str(tmp_path), "--as-of", "2026-02-01T00:00Z"])

    assert balance["count"].sum() > 0


def test_as_of_requires_a_timezone(tmp_path):
    with pytest.raises(SystemExit):
        dataset.main(["--raw-root", str(tmp_path), "--as-of", "2026-02-01T00:00"])


def data_args(argv: list[str]):
    import argparse

    parser = argparse.ArgumentParser()
    dataset.add_data_arguments(parser)
    return parser.parse_args(argv)


def test_training_data_pins_as_of_to_now_when_not_given(tmp_path):
    bars = make_bars(50)
    write_hourly_raw(tmp_path, bars, "2026-02-01T00:00Z")
    now = pd.Timestamp("2026-02-10T12:34:56.789Z")

    loaded, record = dataset.load_training_data(data_args(["--raw-root", str(tmp_path)]), now=now)

    assert record["source"] == "raw_archive"
    assert record["as_of"] == "2026-02-10T12:34:56+00:00"
    assert record["first_bar"] == bars.index[0].isoformat()
    assert record["last_bar"] == bars.index[-1].isoformat()
    # The recorded as_of rebuilds the same bars, even after newer data arrives.
    write_hourly_raw(tmp_path, bars.assign(price=bars.price * 2), "2026-03-01T00:00Z")
    again, _ = dataset.load_training_data(
        data_args(["--raw-root", str(tmp_path), "--as-of", record["as_of"]])
    )
    pd.testing.assert_frame_equal(again, loaded)


def test_training_data_from_a_file_records_its_path(tmp_path):
    bars = make_bars(50)
    path = tmp_path / "raw.parquet"
    pd.DataFrame(
        {"timestamp": bars.index, "price": bars.price.to_numpy(), "volume": bars.volume.to_numpy()}
    ).to_parquet(path, index=False)

    _, record = dataset.load_training_data(data_args(["--data", str(path)]))

    assert record == {
        "source": "file",
        "path": str(path),
        "first_bar": bars.index[0].isoformat(),
        "last_bar": bars.index[-1].isoformat(),
    }
