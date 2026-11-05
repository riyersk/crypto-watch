"""LSTM classifier for market regimes."""

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class LSTMConfig:
    n_features: int
    hidden_size: int = 32
    num_layers: int = 1
    dropout: float = 0.2
    n_classes: int = 3

    def to_dict(self) -> dict:
        return asdict(self)


class RegimeLSTM(nn.Module):
    """Reads a window of hourly feature vectors and scores each regime.

    Input: (batch, seq_len, n_features). Output: (batch, n_classes) logits.
    """

    def __init__(self, config: LSTMConfig) -> None:
        super().__init__()
        self.config = config
        self.lstm = nn.LSTM(
            input_size=config.n_features,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            # PyTorch only applies dropout between stacked LSTM layers.
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.head = nn.Linear(config.hidden_size, config.n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(x)
        last_layer = hidden[-1]  # final hidden state of the top layer
        return self.head(self.dropout(last_layer))
