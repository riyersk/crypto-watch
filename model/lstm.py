"""LSTM classifier for market regimes, and the seed ensemble that serving uses."""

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


class RegimeEnsemble(nn.Module):
    """Several RegimeLSTMs trained alike with different seeds; it predicts their average.

    One small LSTM's predictions depend heavily on its random seed (initial
    weights, batch order, the epoch early stopping keeps): two seeds on the
    same data can disagree more than a retrain on new data. Averaging the
    members' probabilities cancels most of that. The output is the log of the
    mean probability, so a softmax of it is exactly the mean and the argmax is
    the averaged prediction: callers treat it like one model's logits.
    """

    def __init__(self, config: LSTMConfig, size: int) -> None:
        super().__init__()
        if size < 1:
            raise ValueError("An ensemble needs at least one member")
        self.config = config
        self.size = size
        self.members = nn.ModuleList(RegimeLSTM(config) for _ in range(size))

    @classmethod
    def of(cls, members: list[RegimeLSTM]) -> "RegimeEnsemble":
        ensemble = cls(members[0].config, len(members))
        for slot, member in zip(ensemble.members, members, strict=True):
            slot.load_state_dict(member.state_dict())
        return ensemble

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probabilities = torch.stack([torch.softmax(m(x), dim=1) for m in self.members])
        return torch.log(probabilities.mean(dim=0).clamp_min(1e-12))


def load_model(artifact: dict) -> nn.Module:
    """The model in a saved artifact: an ensemble, or a single LSTM (older artifacts)."""
    config = LSTMConfig(**artifact["lstm_config"])
    size = artifact.get("ensemble_size")
    model = RegimeLSTM(config) if size is None else RegimeEnsemble(config, int(size))
    model.load_state_dict(artifact["state_dict"])
    return model
