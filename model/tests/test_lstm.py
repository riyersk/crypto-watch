import torch

from model.lstm import LSTMConfig, RegimeLSTM


def test_forward_returns_one_score_per_regime():
    model = RegimeLSTM(LSTMConfig(n_features=7, hidden_size=8))

    logits = model(torch.zeros(5, 24, 7))

    assert logits.shape == (5, 3)


def test_stacked_layers_work():
    model = RegimeLSTM(LSTMConfig(n_features=3, hidden_size=4, num_layers=2, dropout=0.1))

    assert model(torch.zeros(2, 6, 3)).shape == (2, 3)


def test_config_round_trips_through_dict():
    config = LSTMConfig(n_features=7, hidden_size=16)

    assert LSTMConfig(**config.to_dict()) == config
