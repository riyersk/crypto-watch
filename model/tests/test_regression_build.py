import json

import numpy as np
import pandas as pd
import pytest

from model import regression
from model.train import TrainConfig

FAST = TrainConfig(seq_len=12, hidden_size=4, max_epochs=2, patience=1, batch_size=32)


@pytest.fixture
def raw_data(tmp_path):
    rng = np.random.default_rng(0)
    n = 600
    raw = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01T01:00", periods=n, freq="1h", tz="UTC"),
            "price": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))),
            "volume": 1e9 * (1 + rng.uniform(0, 0.5, n)),
        }
    )
    path = tmp_path / "raw.parquet"
    raw.to_parquet(path, index=False)
    return path


def test_build_reference_writes_a_complete_reference(raw_data, tmp_path):
    directory = tmp_path / "reference"

    expected = regression.build_reference(raw_data, directory, FAST)

    for name in ("bars.parquet", "reference.pt", "expected.json", "parity.npz"):
        assert (directory / name).exists()
    assert json.loads((directory / "expected.json").read_text()) == expected
    assert expected["tolerance"] == regression.DEFAULT_TOLERANCE
    assert set(expected["baselines_macro_f1"]) == {"always_flat", "persistence"}


def test_recorded_score_matches_a_fresh_check(raw_data, tmp_path):
    directory = tmp_path / "reference"
    expected = regression.build_reference(raw_data, directory, FAST)

    assert regression.reference_macro_f1(directory) == pytest.approx(expected["macro_f1"])
    assert regression.main(["check", "--dir", str(directory)])["ok"]


def test_parity_sample_comes_from_the_test_period(raw_data, tmp_path):
    directory = tmp_path / "reference"
    regression.build_reference(raw_data, directory, FAST)

    saved = np.load(directory / "parity.npz")
    _, _, ends, test = regression.reference_windows(directory)

    positions = ends.get_indexer(pd.DatetimeIndex(saved["ends"]))
    assert set(positions) <= set(test)
    assert saved["windows"].shape == (len(positions), FAST.seq_len, 7)
    assert saved["probabilities"].shape == (len(positions), 3)
