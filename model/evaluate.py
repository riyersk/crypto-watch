"""Classification metrics and the baselines a model has to beat."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from model.labels import FLAT, REGIMES, regime_from_return


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Macro-F1 (headline), accuracy, per-class precision/recall/F1 and confusion matrix.

    Confusion matrix rows are true regimes, columns predicted, both in REGIMES order.
    """
    classes = list(range(len(REGIMES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )
    return {
        "macro_f1": float(np.mean(f1)),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(REGIMES)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }


def always_flat(n: int) -> np.ndarray:
    """Baseline: predict 'flat' every time (the majority class)."""
    return np.full(n, FLAT, dtype=np.int64)


def persistence(past_returns: pd.Series, threshold: float) -> np.ndarray:
    """Baseline: predict that the next window's regime repeats the last one's."""
    return regime_from_return(past_returns, threshold).to_numpy()
