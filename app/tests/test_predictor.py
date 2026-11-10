import numpy as np
import pytest
import torch

from app.predictor import Predictor
from app.tests.conftest import FIXTURE_SEQ_LEN
from features.build import FEATURE_COLUMNS
from model.labels import REGIMES, LabelConfig
from model.lstm import LSTMConfig, RegimeEnsemble, RegimeLSTM
from model.sequences import Standardizer
from model.train import TrainConfig, TrainResult, save_artifact


def window(rows: int = FIXTURE_SEQ_LEN) -> np.ndarray:
    return np.random.default_rng(0).normal(size=(rows, len(FEATURE_COLUMNS)))


def test_load_reads_shape_and_version_from_artifact(model_artifact):
    predictor = Predictor.load(model_artifact)

    assert predictor.input_shape == (FIXTURE_SEQ_LEN, len(FEATURE_COLUMNS))
    assert predictor.feature_columns == FEATURE_COLUMNS
    assert predictor.version.startswith("sha256:")


def test_predict_proba_returns_a_distribution_over_regimes(model_artifact):
    probabilities = Predictor.load(model_artifact).predict_proba(window())

    assert list(probabilities) == list(REGIMES)
    assert sum(probabilities.values()) == pytest.approx(1.0)
    assert all(0.0 <= p <= 1.0 for p in probabilities.values())


def test_predictions_are_deterministic(model_artifact):
    predictor = Predictor.load(model_artifact)

    assert predictor.predict_proba(window()) == predictor.predict_proba(window())


def test_wrong_window_shape_is_rejected_with_expected_shape(model_artifact):
    predictor = Predictor.load(model_artifact)

    with pytest.raises(ValueError, match=f"Expected {FIXTURE_SEQ_LEN} rows"):
        predictor.predict_proba(window(rows=FIXTURE_SEQ_LEN + 1))


def test_batch_matches_single_predictions(model_artifact):
    predictor = Predictor.load(model_artifact)
    windows = np.stack([window(), window() * 2])

    batch = predictor.predict_proba_batch(windows)

    assert batch.shape == (2, len(REGIMES))
    assert batch[0].tolist() == pytest.approx(list(predictor.predict_proba(windows[0]).values()))


def test_batch_rejects_wrong_shape(model_artifact):
    predictor = Predictor.load(model_artifact)

    with pytest.raises(ValueError, match="Expected"):
        predictor.predict_proba_batch(window()[np.newaxis, :-1])


def test_single_prediction_rejects_non_2d_input(model_artifact):
    with pytest.raises(ValueError, match="2-D window"):
        Predictor.load(model_artifact).predict_proba(np.zeros(3))


def test_an_ensemble_artifact_predicts_its_members_average(tmp_path):
    n_features = len(FEATURE_COLUMNS)
    members = []
    for seed in (1, 2):
        torch.manual_seed(seed)
        members.append(RegimeLSTM(LSTMConfig(n_features=n_features, hidden_size=4)).eval())
    result = TrainResult(
        model=RegimeEnsemble.of(members),
        scaler=Standardizer(mean=(0.0,) * n_features, std=(1.0,) * n_features),
        metrics={},
    )
    path = save_artifact(
        result, LabelConfig(), TrainConfig(seq_len=FIXTURE_SEQ_LEN, hidden_size=4), tmp_path
    )
    window = np.random.default_rng(0).normal(size=(FIXTURE_SEQ_LEN, n_features))

    predicted = Predictor.load(path).predict_proba(window)

    with torch.no_grad():
        x = torch.from_numpy(window[np.newaxis].astype(np.float32))
        expected = torch.stack([torch.softmax(m(x), dim=1) for m in members]).mean(dim=0)[0]
    assert list(predicted.values()) == pytest.approx(expected.tolist(), abs=1e-6)
