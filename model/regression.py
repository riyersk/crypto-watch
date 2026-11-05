"""Model regression gate: a frozen data snapshot, reference model and expected results.

CI runs the reference model through the *current* feature and serving code and
checks that (1) test-period macro-F1 hasn't dropped and (2) recomputed feature
windows and served probabilities match the saved ones (train/serve parity).

Rebuild the reference only when a change to the features or model is intended:
    uv run python -m model.regression build
Check it locally:
    uv run python -m model.regression check
"""

import argparse
import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from app.predictor import Predictor
from model.dataset import DEFAULT_DATA, load_bars, make_dataset
from model.evaluate import evaluate
from model.labels import LabelConfig
from model.sequences import make_windows, time_split
from model.train import TrainConfig, save_artifact, train_model

REFERENCE_DIR = Path(__file__).parent / "regression"
BARS_FILE = "bars.parquet"
MODEL_FILE = "reference.pt"
EXPECTED_FILE = "expected.json"
PARITY_FILE = "parity.npz"
# Inference is deterministic, but floating point differs slightly between
# platforms (the reference is built on macOS, CI runs on Linux).
DEFAULT_TOLERANCE = 0.01
PARITY_SAMPLES = 16


def reference_windows(
    directory: Path = REFERENCE_DIR,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, np.ndarray]:
    """Recompute windows from the frozen bars with the current code.

    Returns windows, labels, window end times, and the test-split positions,
    using the label and sequence settings stored in the reference model.
    """
    artifact = torch.load(directory / MODEL_FILE, weights_only=True)
    label_config = LabelConfig(**artifact["label_config"])
    features, labels = make_dataset(load_bars(directory / BARS_FILE), label_config)
    x, y, ends = make_windows(features, labels, int(artifact["train_config"]["seq_len"]))
    _, _, test = time_split(ends, embargo=pd.Timedelta(hours=label_config.horizon_bars))
    return x, y, ends, test


def reference_macro_f1(directory: Path = REFERENCE_DIR) -> float:
    """Test-period macro-F1 of the reference model, scored through the serving predictor."""
    x, y, _, test = reference_windows(directory)
    probabilities = Predictor.load(directory / MODEL_FILE).predict_proba_batch(x[test])
    return evaluate(y[test], probabilities.argmax(axis=1))["macro_f1"]


def load_expected(directory: Path = REFERENCE_DIR) -> dict[str, Any]:
    return json.loads((directory / EXPECTED_FILE).read_text())


def build_reference(
    data: Path,
    directory: Path = REFERENCE_DIR,
    config: TrainConfig | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    """Freeze the data, train the reference model, and record expected results."""
    directory.mkdir(parents=True, exist_ok=True)
    pd.read_parquet(data).to_parquet(directory / BARS_FILE, index=False)

    label_config, config = LabelConfig(), config or TrainConfig()
    result = train_model(load_bars(directory / BARS_FILE), label_config, config)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copyfile(
            save_artifact(result, label_config, config, Path(tmp)), directory / MODEL_FILE
        )

    x, _, ends, test = reference_windows(directory)
    picks = np.unique(np.linspace(0, len(test) - 1, PARITY_SAMPLES).astype(int))
    sample = test[picks]
    predictor = Predictor.load(directory / MODEL_FILE)
    np.savez(
        directory / PARITY_FILE,
        windows=x[sample],
        probabilities=predictor.predict_proba_batch(x[sample]),
        ends=np.array([str(t) for t in ends[sample]]),
    )

    expected = {
        "macro_f1": reference_macro_f1(directory),
        "tolerance": tolerance,
        "baselines_macro_f1": {
            name: scores["macro_f1"] for name, scores in result.metrics["baselines"].items()
        },
        "test_period": result.metrics["test_period"],
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (directory / EXPECTED_FILE).write_text(json.dumps(expected, indent=2) + "\n")
    return expected


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Build or check the model regression reference.")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="freeze data and train a new reference model")
    build.add_argument("--data", type=Path, default=DEFAULT_DATA)
    build.add_argument("--dir", type=Path, default=REFERENCE_DIR)
    check = commands.add_parser("check", help="score the reference model with the current code")
    check.add_argument("--dir", type=Path, default=REFERENCE_DIR)
    args = parser.parse_args(argv)

    if args.command == "build":
        expected = build_reference(args.data, args.dir)
        print(f"Built reference in {args.dir}: macro-F1 {expected['macro_f1']:.4f}")
        return expected

    expected = load_expected(args.dir)
    score = reference_macro_f1(args.dir)
    floor = expected["macro_f1"] - expected["tolerance"]
    status = "OK" if score >= floor else "REGRESSION"
    recorded = expected["macro_f1"]
    print(f"{status}: macro-F1 {score:.4f} (recorded {recorded:.4f}, floor {floor:.4f})")
    return {"macro_f1": score, "floor": floor, "ok": score >= floor}


if __name__ == "__main__":
    main()
