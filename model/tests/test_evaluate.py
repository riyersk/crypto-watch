import numpy as np
import pandas as pd
import pytest

from model.evaluate import always_flat, evaluate, persistence
from model.labels import BEARISH, BULLISH, FLAT


def test_perfect_predictions_score_one():
    y = np.array([BEARISH, FLAT, BULLISH, FLAT])

    result = evaluate(y, y)

    assert result["macro_f1"] == 1.0
    assert result["accuracy"] == 1.0


def test_always_flat_scores_poorly_on_macro_f1_despite_high_accuracy():
    y = np.array([FLAT] * 8 + [BEARISH, BULLISH])

    result = evaluate(y, always_flat(len(y)))

    assert result["accuracy"] == pytest.approx(0.8)
    # flat F1 = 2*0.8*1/1.8 = 0.889; bearish and bullish F1 = 0
    assert result["macro_f1"] == pytest.approx(0.889 / 3, abs=1e-3)


def test_per_class_metrics_and_confusion_matrix():
    y_true = np.array([BEARISH, BEARISH, FLAT, BULLISH])
    y_pred = np.array([BEARISH, FLAT, FLAT, FLAT])

    result = evaluate(y_true, y_pred)

    assert result["per_class"]["bearish"] == {
        "precision": 1.0,
        "recall": 0.5,
        "f1": pytest.approx(2 / 3),
        "support": 2,
    }
    assert result["per_class"]["bullish"]["recall"] == 0.0
    # rows = true (bearish, flat, bullish), columns = predicted
    assert result["confusion_matrix"] == [[1, 1, 0], [0, 1, 0], [0, 1, 0]]


def test_persistence_repeats_the_past_regime():
    past = pd.Series([0.02, 0.0, -0.02])

    assert persistence(past, threshold=0.01).tolist() == [BULLISH, FLAT, BEARISH]
