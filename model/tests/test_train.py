import json

import numpy as np
import pandas as pd
import pytest
import torch

from features.build import FEATURE_COLUMNS
from model import train
from model.labels import LabelConfig
from model.lstm import LSTMConfig, RegimeEnsemble, RegimeLSTM, load_model
from model.sequences import Standardizer

# Small and fast: a few epochs on synthetic data, checking the mechanics, not accuracy.
# Two members, so everything that trains also goes through the ensemble.
FAST = train.TrainConfig(
    seq_len=12, hidden_size=4, max_epochs=2, patience=1, batch_size=32, ensemble=2
)


def make_bars(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2026-01-01T01:00", periods=n, freq="1h", tz="UTC")
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    volume = 1e9 * (1 + rng.uniform(0, 0.5, n))
    return pd.DataFrame({"price": price, "volume": volume}, index=index)


def test_class_weights_are_inverse_frequency():
    weights = train.class_weights(np.array([0, 1, 1, 1]))

    assert weights.tolist() == pytest.approx([4 / 3, 4 / 9, 4 / 3])  # unseen class gets weight 4/3


def test_train_model_reports_model_and_baseline_metrics():
    result = train.train_model(make_bars(), LabelConfig(), FAST)
    metrics = result.metrics

    assert set(metrics["baselines"]) == {"always_flat", "persistence"}
    for scores in (metrics["model"], *metrics["baselines"].values()):
        assert 0.0 <= scores["macro_f1"] <= 1.0
    # Summed over the members.
    assert FAST.ensemble <= metrics["epochs_trained"] <= FAST.max_epochs * FAST.ensemble
    assert min(metrics["samples"].values()) > 0
    assert len(result.history) == metrics["epochs_trained"]


def test_training_is_reproducible_with_a_fixed_seed():
    first = train.train_model(make_bars(), LabelConfig(), FAST)
    second = train.train_model(make_bars(), LabelConfig(), FAST)

    assert first.metrics == second.metrics


def test_each_member_trains_with_its_own_seed():
    result = train.train_model(make_bars(), LabelConfig(), FAST)
    members = result.model.members

    assert result.metrics["members"] == 2
    assert {row["member"] for row in result.history} == {0, 1}
    assert [row["step"] for row in result.history] == list(range(1, len(result.history) + 1))
    first, second = (torch.cat([p.flatten() for p in m.parameters()]) for m in members)
    assert not torch.equal(first, second)


def test_one_member_is_saved_in_the_original_single_model_format(tmp_path):
    single = train.TrainConfig(**{**FAST.__dict__, "ensemble": 1})
    result = train.train_model(make_bars(), LabelConfig(), single)

    path = train.save_artifact(result, LabelConfig(), single, tmp_path)
    artifact = torch.load(path, weights_only=True)

    # What images before ensembles load: no ensemble_size, an LSTM's own keys.
    assert "ensemble_size" not in artifact
    assert all(not key.startswith("members.") for key in artifact["state_dict"])
    reloaded = RegimeLSTM(LSTMConfig(**artifact["lstm_config"]))
    reloaded.load_state_dict(artifact["state_dict"])


def test_too_little_data_raises():
    with pytest.raises(ValueError, match="Not enough data"):
        train.train_model(make_bars(n=180), LabelConfig(), FAST)


def test_saved_artifact_reloads_and_reproduces_predictions(tmp_path):
    result = train.train_model(make_bars(), LabelConfig(), FAST)

    path = train.save_artifact(result, LabelConfig(), FAST, tmp_path)
    artifact = torch.load(path, weights_only=True)

    assert artifact["feature_columns"] == FEATURE_COLUMNS
    assert (tmp_path / "metrics.json").exists()
    assert artifact["ensemble_size"] == FAST.ensemble
    reloaded = load_model(artifact)
    assert isinstance(reloaded, RegimeEnsemble) and reloaded.size == FAST.ensemble
    scaler = Standardizer.from_dict(artifact["scaler"])
    x = scaler.transform(np.random.default_rng(1).normal(size=(5, FAST.seq_len, 7)))
    assert train.predict(reloaded, x).tolist() == train.predict(result.model, x).tolist()


def test_main_trains_from_parquet_and_prints_summary(tmp_path, capsys):
    bars = make_bars()
    raw = pd.DataFrame(
        {"timestamp": bars.index, "price": bars.price.to_numpy(), "volume": bars.volume.to_numpy()}
    )
    data = tmp_path / "raw.parquet"
    raw.to_parquet(data, index=False)

    train.main(
        ["--data", str(data), "--output-dir", str(tmp_path / "out"), "--max-epochs", "1"]
        + ["--seq-len", "12", "--hidden-size", "4"]
    )

    output = capsys.readouterr().out
    assert "macro-F1" in output and "always_flat" in output and "persistence" in output
    assert (tmp_path / "out" / "model.pt").exists()


def test_main_records_the_data_it_trained_on(tmp_path, capsys):
    from streamer.raw import RawSeries, write_raw

    bars = make_bars()
    rows = pd.DataFrame(
        {
            "timestamp": bars.index,
            "price": bars.price.to_numpy(),
            "volume": bars.volume.to_numpy(),
            "received_at": pd.Timestamp("2026-02-01T00:00Z"),
        }
    )
    write_raw(rows, tmp_path / "raw", RawSeries("coingecko", "1h", "bitcoin"))
    out = tmp_path / "out"

    train.main(
        ["--raw-root", str(tmp_path / "raw"), "--output-dir", str(out), "--max-epochs", "1"]
        + ["--seq-len", "12", "--hidden-size", "4"]
    )

    data = torch.load(out / "model.pt", weights_only=True)["data"]
    assert data["source"] == "raw_archive"
    assert data["first_bar"] == bars.index[0].isoformat()
    assert json.loads((out / "metrics.json").read_text())["data"] == data
    assert f"--as-of {data['as_of']}" in capsys.readouterr().out


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the no-GPU error")
def test_cuda_without_a_gpu_is_a_clear_error(tmp_path, capsys):
    with pytest.raises(SystemExit):
        train.main(["--data", str(tmp_path / "unused.parquet"), "--device", "cuda"])

    assert "sees no GPU" in capsys.readouterr().err


def test_trained_model_is_returned_on_cpu():
    result = train.train_model(make_bars(), LabelConfig(), FAST)

    assert {p.device.type for p in result.model.parameters()} == {"cpu"}
