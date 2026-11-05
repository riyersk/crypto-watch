"""Model regression gate: runs the committed reference model through the current code.

If one of these fails after an intentional change to features or the model,
rebuild the reference in the same PR: uv run python -m model.regression build
"""

import numpy as np
import pandas as pd
import pytest

from app.predictor import Predictor
from model.regression import (
    MODEL_FILE,
    PARITY_FILE,
    REFERENCE_DIR,
    load_expected,
    reference_macro_f1,
    reference_windows,
)

pytestmark = pytest.mark.regression


def test_macro_f1_has_not_regressed():
    expected = load_expected()
    floor = expected["macro_f1"] - expected["tolerance"]

    score = reference_macro_f1()

    assert score >= floor, (
        f"Reference model macro-F1 dropped to {score:.4f} "
        f"(recorded {expected['macro_f1']:.4f}, floor {floor:.4f})"
    )


def test_feature_windows_match_the_saved_reference():
    saved = np.load(REFERENCE_DIR / PARITY_FILE)
    x, _, ends, _ = reference_windows()

    positions = ends.get_indexer(pd.DatetimeIndex(saved["ends"]))

    assert (positions >= 0).all(), "Saved windows are missing from the recomputed dataset"
    np.testing.assert_allclose(x[positions], saved["windows"], rtol=1e-5, atol=1e-6)


def test_served_probabilities_match_the_saved_reference():
    saved = np.load(REFERENCE_DIR / PARITY_FILE)

    probabilities = Predictor.load(REFERENCE_DIR / MODEL_FILE).predict_proba_batch(
        saved["windows"]
    )

    np.testing.assert_allclose(probabilities, saved["probabilities"], atol=1e-5)
