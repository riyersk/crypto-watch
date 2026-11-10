"""Train the LSTM regime classifier on CPU and report test metrics.

Usage:
    uv run python -m model.train                     # raw archive (hourly) -> artifacts/
    MLFLOW_TRACKING_URI=http://... uv run python -m model.train   # also log to MLflow
    uv run python -m model.train --as-of 2026-11-05T00:00Z
    uv run python -m model.train --data some.parquet --max-epochs 20 --seq-len 48
"""

import argparse
import copy
import json
import os
import random
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from features.build import FEATURE_COLUMNS
from model.dataset import add_data_arguments, load_training_data, make_dataset
from model.evaluate import always_flat, evaluate, persistence
from model.labels import REGIMES, LabelConfig
from model.lstm import LSTMConfig, RegimeEnsemble, RegimeLSTM
from model.sequences import Standardizer, make_windows, time_split

DEFAULT_OUTPUT_DIR = Path("artifacts")
N_CLASSES = len(REGIMES)


@dataclass(frozen=True)
class TrainConfig:
    seq_len: int = 24  # hours of history per prediction
    hidden_size: int = 32
    num_layers: int = 1
    dropout: float = 0.2
    learning_rate: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 10  # stop after this many epochs without a better validation macro-F1
    seed: int = 42  # the first member's; member i uses seed + i
    device: str = "cpu"  # "cuda" on the GPU runner; the returned model is always on CPU
    ensemble: int = 5  # members trained with consecutive seeds, their probabilities averaged


@dataclass
class TrainResult:
    model: RegimeEnsemble | RegimeLSTM  # one member is saved as a plain LSTM
    scaler: Standardizer
    metrics: dict[str, Any]
    history: list[dict[str, float]] = field(default_factory=list)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_weights(y: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    """Inverse-frequency weights: rare regimes count more in the loss."""
    counts = np.bincount(y, minlength=n_classes)
    return len(y) / (n_classes * np.maximum(counts, 1))


def predict(model: torch.nn.Module, x: np.ndarray) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        return model(torch.from_numpy(x).to(device)).argmax(dim=1).cpu().numpy()


def fit(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    config: TrainConfig,
) -> tuple[RegimeLSTM, list[dict[str, float]]]:
    """Train with class-weighted loss; keep the epoch with the best validation macro-F1.

    Trains on ``config.device`` and returns the model on CPU, so evaluation and
    the saved artifact are the same wherever it was trained.
    """
    device = torch.device(config.device)
    model = RegimeLSTM(
        LSTMConfig(
            n_features=x_train.shape[-1],
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout,
        )
    ).to(device)
    weights = torch.tensor(class_weights(y_train), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )

    best_f1, best_state, stale, history = -1.0, None, 0, []
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)

        val_f1 = evaluate(y_val, predict(model, x_val))["macro_f1"]
        history.append(
            {"epoch": epoch, "train_loss": total_loss / len(y_train), "val_macro_f1": val_f1}
        )
        if val_f1 > best_f1:
            best_f1, best_state, stale = val_f1, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= config.patience:
                break

    model.load_state_dict(best_state)
    return model.to("cpu"), history


def train_model(
    bars: pd.DataFrame,
    label_config: LabelConfig | None = None,
    config: TrainConfig | None = None,
) -> TrainResult:
    """Build windows, split by time, scale, train each member and evaluate on the test split.

    Each member trains like a single model (its own seed and early stopping);
    the ensemble averages their probabilities, and all metrics are the
    ensemble's.
    """
    label_config = label_config or LabelConfig()
    config = config or TrainConfig()

    features, labels = make_dataset(bars, label_config)
    x, y, times = make_windows(features, labels, config.seq_len)
    train, val, test = time_split(times, embargo=pd.Timedelta(hours=label_config.horizon_bars))
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError(f"Not enough data: {len(x)} windows for train/val/test")

    scaler = Standardizer.fit(x[train])
    x = scaler.transform(x)
    members, history = [], []
    for i in range(config.ensemble):
        member_config = replace(config, seed=config.seed + i)
        set_seed(member_config.seed)
        member, rows = fit(x[train], y[train], x[val], y[val], member_config)
        members.append(member)
        history += [
            {"member": i, "step": len(history) + n + 1, **row} for n, row in enumerate(rows)
        ]
    # One member stays a plain LSTM, so its artifact is in the original format
    # that every released image loads (see TRAIN_ENSEMBLE in docs/ops/retraining.md).
    model = members[0].eval() if config.ensemble == 1 else RegimeEnsemble.of(members).eval()

    h = label_config.horizon_bars
    past_returns = (bars.price / bars.price.shift(h) - 1).reindex(times[test])
    y_test = y[test]
    metrics = {
        "model": evaluate(y_test, predict(model, x[test])),
        "baselines": {
            "always_flat": evaluate(y_test, always_flat(len(y_test))),
            "persistence": evaluate(y_test, persistence(past_returns, label_config.threshold)),
        },
        "best_val_macro_f1": evaluate(y[val], predict(model, x[val]))["macro_f1"],
        "epochs_trained": len(history),  # summed over the members
        "members": config.ensemble,
        "samples": {"train": len(train), "val": len(val), "test": len(test)},
        "test_period": [str(times[test][0]), str(times[test][-1])],
    }
    return TrainResult(model=model, scaler=scaler, metrics=metrics, history=history)


def save_artifact(
    result: TrainResult,
    label_config: LabelConfig,
    config: TrainConfig,
    output_dir: Path,
    data: dict[str, str] | None = None,
) -> Path:
    """Save everything serving needs to reproduce predictions, plus metrics.

    ``data`` records which data the model was trained on (see
    ``model.dataset.load_training_data``). Only plain types are stored, so the
    file loads with torch.load(weights_only=True).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "model.pt"
    # Only ensembles record a size; artifacts without one hold a single LSTM.
    ensemble = {"ensemble_size": result.model.size} if hasattr(result.model, "size") else {}
    torch.save(
        {
            "state_dict": result.model.state_dict(),
            "lstm_config": result.model.config.to_dict(),
            **ensemble,
            "train_config": asdict(config),
            "label_config": asdict(label_config),
            "feature_columns": list(FEATURE_COLUMNS),
            "scaler": result.scaler.to_dict(),
            "metrics": result.metrics,
            "data": data,
        },
        path,
    )
    (output_dir / "metrics.json").write_text(
        json.dumps({"data": data, "metrics": result.metrics, "history": result.history}, indent=2)
    )
    return path


def summary(metrics: dict[str, Any]) -> str:
    """Human-readable comparison of the model against the baselines."""
    rows = {"lstm": metrics["model"], **metrics["baselines"]}
    lines = [
        f"Test period {metrics['test_period'][0]} to {metrics['test_period'][1]}, "
        f"samples {metrics['samples']}, {metrics.get('members', 1)} members, "
        f"epochs {metrics['epochs_trained']}",
        "",
        f"{'':14}{'macro-F1':>9}{'accuracy':>10}"
        + "".join(f"{name + ' P/R':>16}" for name in REGIMES),
    ]
    for name, m in rows.items():
        per_class = "".join(
            f"{m['per_class'][r]['precision']:>9.2f}/{m['per_class'][r]['recall']:<6.2f}"
            for r in REGIMES
        )
        lines.append(f"{name:14}{m['macro_f1']:>9.3f}{m['accuracy']:>10.3f}{per_class}")
    lines += ["", "LSTM confusion matrix (rows = true, columns = predicted):"]
    matrix = metrics["model"]["confusion_matrix"]
    lines += [f"  {r:>8} {row}" for r, row in zip(REGIMES, matrix, strict=True)]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> TrainResult:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Train the LSTM regime classifier.")
    add_data_arguments(parser)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seq-len", type=int, default=defaults.seq_len)
    parser.add_argument("--hidden-size", type=int, default=defaults.hidden_size)
    parser.add_argument("--max-epochs", type=int, default=defaults.max_epochs)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument(
        "--ensemble",
        type=int,
        default=defaults.ensemble,
        help="members to train and average (1 for a single model)",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=defaults.device,
        help="train on the GPU with cuda (fails if no GPU is available)",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI"),
        help="log to this MLflow server (default: $MLFLOW_TRACKING_URI; not tracked if unset)",
    )
    parser.add_argument(
        "--no-register", action="store_true", help="log to MLflow but never register the model"
    )
    args = parser.parse_args(argv)

    config = TrainConfig(
        seq_len=args.seq_len,
        hidden_size=args.hidden_size,
        max_epochs=args.max_epochs,
        seed=args.seed,
        device=args.device,
        ensemble=args.ensemble,
    )
    if config.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda, but PyTorch sees no GPU (is the CUDA build installed?)")
    label_config = LabelConfig()
    bars, data = load_training_data(args)
    result = train_model(bars, label_config, config)
    path = save_artifact(result, label_config, config, args.output_dir, data)

    if data["source"] == "raw_archive":
        print(f"Raw archive as of {data['as_of']} (rebuild with --as-of {data['as_of']})")
    print(summary(result.metrics))
    print(f"\nSaved {path} and {args.output_dir / 'metrics.json'}")

    if args.tracking_uri:
        # Imported only when tracking: MLflow is in the "train" dependency group,
        # which the serving image doesn't install.
        from model.tracking import log_training_run

        tracked = log_training_run(
            args.output_dir,
            result,
            label_config,
            config,
            data,
            tracking_uri=args.tracking_uri,
            register=not args.no_register,
        )
        print(f"MLflow run {tracked.run_id}: evaluation {tracked.gate_detail}")
        if tracked.model_version:
            print(f"Registered crypto-watch-regime version {tracked.model_version}")
    return result


if __name__ == "__main__":
    main()
