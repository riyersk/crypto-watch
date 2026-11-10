import pytest
import torch

from model.lstm import LSTMConfig, RegimeEnsemble, RegimeLSTM, load_model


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


def members(n: int) -> list[RegimeLSTM]:
    result = []
    for seed in range(n):
        torch.manual_seed(seed)
        result.append(RegimeLSTM(LSTMConfig(n_features=3, hidden_size=4)).eval())
    return result


def test_an_ensemble_predicts_its_members_average_probability():
    models = members(3)
    ensemble = RegimeEnsemble.of(models).eval()
    x = torch.randn(5, 6, 3)

    with torch.no_grad():
        expected = torch.stack([torch.softmax(m(x), dim=1) for m in models]).mean(dim=0)
        actual = torch.softmax(ensemble(x), dim=1)

    assert torch.allclose(actual, expected, atol=1e-6)


def test_load_model_reads_single_and_ensemble_artifacts():
    single, ensemble = members(1)[0], RegimeEnsemble.of(members(2))
    config = single.config.to_dict()

    old = load_model({"lstm_config": config, "state_dict": single.state_dict()})
    new = load_model(
        {"lstm_config": config, "state_dict": ensemble.state_dict(), "ensemble_size": 2}
    )

    assert type(old) is RegimeLSTM
    assert isinstance(new, RegimeEnsemble) and new.size == 2


def test_an_ensemble_needs_members():
    with pytest.raises(ValueError):
        RegimeEnsemble(LSTMConfig(n_features=3), 0)
