"""Log training runs to MLflow and register models that pass the evaluation gate.

Every tracked run records parameters, metrics (with the baselines), the
per-epoch history, data lineage (the raw archive's as_of and first/last bar),
the git commit, and the model file. If the model beats every baseline on test
macro-F1, it's registered as a new version of ``crypto-watch-regime``, tagged
``evaluation=passed``. No alias is set here: the retraining pipeline moves
``staging`` after the KS test (see docs/ops/mlflow.md).

Connection settings come from MLflow's own environment variables:
MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD.
"""

import json
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from features.build import FEATURE_COLUMNS
from model.labels import REGIMES, LabelConfig

EXPERIMENT = "crypto-watch-regime"
REGISTERED_MODEL = "crypto-watch-regime"
MODEL_ARTIFACT_DIR = "model"  # the run's model.pt is logged under this folder


@dataclass(frozen=True)
class TrackingResult:
    run_id: str
    experiment_id: str
    gate_passed: bool
    gate_detail: str
    model_version: str | None  # registered version, if the gate passed and registering is on

    def save(self, output_dir: Path) -> Path:
        """Write the result next to the model, for reports and later pipeline steps."""
        path = output_dir / "mlflow.json"
        path.write_text(json.dumps(asdict(self), indent=2))
        return path


def evaluation_gate(metrics: dict[str, Any], margin: float = 0.0) -> tuple[bool, str]:
    """Pass when test macro-F1 beats every baseline by more than ``margin``."""
    model_f1 = metrics["model"]["macro_f1"]
    name, best = max(
        ((n, m["macro_f1"]) for n, m in metrics["baselines"].items()), key=lambda item: item[1]
    )
    passed = model_f1 > best + margin
    verdict = "beats" if passed else "does not beat"
    return passed, f"test macro-F1 {model_f1:.4f} {verdict} {name} {best:.4f}"


def run_params(label_config: LabelConfig, config: Any, data: dict[str, str] | None) -> dict:
    """Training and label settings plus data lineage, as flat MLflow parameters."""
    params = {f"train.{k}": v for k, v in asdict(config).items()}
    params |= {f"label.{k}": v for k, v in asdict(label_config).items()}
    params |= {f"data.{k}": v for k, v in (data or {}).items()}
    return params


def run_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Test results for the model and baselines, as flat MLflow metrics."""
    model = metrics["model"]
    flat = {
        "test_macro_f1": model["macro_f1"],
        "test_accuracy": model["accuracy"],
        "best_val_macro_f1": metrics["best_val_macro_f1"],
        "epochs_trained": metrics["epochs_trained"],
    }
    flat |= {f"test_f1_{r}": model["per_class"][r]["f1"] for r in REGIMES}
    flat |= {f"baseline_{n}_macro_f1": m["macro_f1"] for n, m in metrics["baselines"].items()}
    flat |= {f"samples_{split}": n for split, n in metrics["samples"].items()}
    return flat


def git_commit() -> str:
    """The commit being trained: GITHUB_SHA in CI, otherwise the local checkout's HEAD."""
    if sha := os.environ.get("GITHUB_SHA"):
        return sha
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=5
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def register_version(client: MlflowClient, run: Any, tags: dict[str, str]) -> str:
    """Register the run's model directory as a new version; returns the version number."""
    try:
        client.create_registered_model(REGISTERED_MODEL)
    except MlflowException as err:
        if err.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    source = f"{run.info.artifact_uri}/{MODEL_ARTIFACT_DIR}"
    version = client.create_model_version(
        REGISTERED_MODEL, source, run_id=run.info.run_id, tags=tags
    )
    return str(version.version)


def log_training_run(
    output_dir: Path,
    result: Any,
    label_config: LabelConfig,
    config: Any,
    data: dict[str, str] | None,
    tracking_uri: str | None = None,
    register: bool = True,
    margin: float = 0.0,
) -> TrackingResult:
    """Log a finished training run (saved in ``output_dir``) and register it if it passes.

    The result is also written to ``output_dir/mlflow.json``.
    """
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    passed, detail = evaluation_gate(result.metrics, margin)
    evaluation = "passed" if passed else "failed"
    commit = git_commit()

    with mlflow.start_run() as run:
        mlflow.log_params(run_params(label_config, config, data))
        mlflow.log_metrics(run_metrics(result.metrics))
        for row in result.history:
            mlflow.log_metrics(
                {"train_loss": row["train_loss"], "val_macro_f1": row["val_macro_f1"]},
                step=int(row.get("step", row["epoch"])),  # across the ensemble's members
            )
        mlflow.set_tags(
            {
                "git_commit": commit,
                "feature_columns": ",".join(FEATURE_COLUMNS),
                "evaluation": evaluation,
                "evaluation_detail": detail,
            }
        )
        mlflow.log_artifact(str(output_dir / "model.pt"), artifact_path=MODEL_ARTIFACT_DIR)
        mlflow.log_artifact(str(output_dir / "metrics.json"))

        version = None
        if passed and register:
            tags = {"evaluation": evaluation, "git_commit": commit}
            version = register_version(MlflowClient(), run, tags)

    tracked = TrackingResult(run.info.run_id, run.info.experiment_id, passed, detail, version)
    tracked.save(output_dir)
    return tracked
