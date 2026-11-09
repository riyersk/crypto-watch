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
    monkeypatch.delenv("CHAMPION_URI", raising=False)
    monkeypatch.delenv("RELOAD_TOKEN", raising=False)
    monkeypatch.delenv("APP_VERSION", raising=False)
    monkeypatch.delenv("RECORD_PREDICTIONS", raising=False)
    # Read Redis on every request, so tests see a write immediately; the
    # background refresh has its own tests (test_window_cache.py).
    monkeypatch.setenv("WINDOW_REFRESH_SECONDS", "0")
    monkeypatch.delenv("APP_COMMIT", raising=False)
    monkeypatch.setenv("MODEL_CACHE_DIR", str(tmp_path / "model-cache"))


def make_artifact(directory: Path, seed: int = 0, nan_weights: bool = False) -> Path:
    """A tiny untrained model saved in the real artifact format (seed changes its weights)."""
    torch.manual_seed(seed)
    n_features = len(FEATURE_COLUMNS)
    model = RegimeLSTM(LSTMConfig(n_features=n_features, hidden_size=4))
    if nan_weights:
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(float("nan"))
    result = TrainResult(
        model=model,
        scaler=Standardizer(mean=(0.0,) * n_features, std=(1.0,) * n_features),
        metrics={},
    )
    config = TrainConfig(seq_len=FIXTURE_SEQ_LEN, hidden_size=4)
    return save_artifact(result, LabelConfig(), config, directory)


@pytest.fixture
def model_artifact(tmp_path) -> Path:
    """A tiny untrained model saved in the real artifact format."""
    return make_artifact(tmp_path / "artifact")
