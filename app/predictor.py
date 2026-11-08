"""Load a trained model artifact and score feature windows."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from model.labels import REGIMES
from model.lstm import LSTMConfig, RegimeLSTM
from model.sequences import Standardizer


def artifact_version(path: Path) -> str:
    """Short content hash, so /health shows exactly which model file is loaded."""
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()[:12]


class Predictor:
    """A trained model plus the scaling and input shape it was trained with."""

    def __init__(
        self,
        model: RegimeLSTM,
        scaler: Standardizer,
        feature_columns: list[str],
        seq_len: int,
        version: str,
    ) -> None:
        self.model = model.eval()
        self.scaler = scaler
        self.feature_columns = feature_columns
        self.seq_len = seq_len
        self.version = version

    @classmethod
    def load(cls, path: Path) -> "Predictor":
        artifact = torch.load(path, weights_only=True)
        model = RegimeLSTM(LSTMConfig(**artifact["lstm_config"]))
        model.load_state_dict(artifact["state_dict"])
        return cls(
            model=model,
            scaler=Standardizer.from_dict(artifact["scaler"]),
            feature_columns=list(artifact["feature_columns"]),
            seq_len=int(artifact["train_config"]["seq_len"]),
            version=artifact_version(path),
        )

    @property
    def input_shape(self) -> tuple[int, int]:
        return self.seq_len, len(self.feature_columns)

    def predict_proba_batch(self, windows: np.ndarray) -> np.ndarray:
        """Probabilities (n, n_regimes) for raw windows shaped (n, seq_len, n_features)."""
        if windows.ndim != 3 or windows.shape[1:] != self.input_shape:
            raise ValueError(
                f"Expected {self.seq_len} rows of {len(self.feature_columns)} features "
                f"({', '.join(self.feature_columns)}), got shape {windows.shape[1:]}"
            )
        x = self.scaler.transform(windows.astype(np.float32))
        with torch.no_grad():
            return torch.softmax(self.model(torch.from_numpy(x)), dim=1).numpy()

    def predict_proba(self, window: np.ndarray) -> dict[str, float]:
        """Regime probabilities for one window of raw (unscaled) features, oldest row first."""
        if window.ndim != 2:
            raise ValueError(f"Expected a 2-D window {self.input_shape}, got shape {window.shape}")
        probabilities = self.predict_proba_batch(window[np.newaxis])[0]
        return dict(zip(REGIMES, probabilities.tolist(), strict=True))
