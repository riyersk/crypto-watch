from pathlib import Path

import pytest
import torch

from features.build import FEATURE_COLUMNS
from model.labels import LabelConfig
from model.lstm import LSTMConfig, RegimeLSTM
from model.sequences import Standardizer
from model.train import TrainConfig, TrainResult, save_artifact

FIXTURE_SEQ_LEN = 4


@pytest.fixture(autouse=True)
def no_default_model(monkeypatch, tmp_path):
    """Keep tests independent of any model trained locally in artifacts/."""
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "no-model.pt"))
    monkeypatch.delenv("REDIS_URL", raising=False)  # no live features unless a test adds them
    monkeypatch.delenv("FEATURE_MAX_AGE_MINUTES", raising=False)
    monkeypatch.delenv("MODEL_URI", raising=False)
    monkeypatch.setenv("MODEL_CACHE_DIR", str(tmp_path / "model-cache"))


@pytest.fixture
def model_artifact(tmp_path) -> Path:
    """A tiny untrained model saved in the real artifact format."""
    torch.manual_seed(0)
    n_features = len(FEATURE_COLUMNS)
    result = TrainResult(
        model=RegimeLSTM(LSTMConfig(n_features=n_features, hidden_size=4)),
        scaler=Standardizer(mean=(0.0,) * n_features, std=(1.0,) * n_features),
        metrics={},
    )
    config = TrainConfig(seq_len=FIXTURE_SEQ_LEN, hidden_size=4)
    return save_artifact(result, LabelConfig(), config, tmp_path / "artifact")
