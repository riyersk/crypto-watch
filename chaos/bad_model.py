"""Chaos scenario 10: a useless model must not get past the model gates.

The model loads and returns valid probabilities, but it's untrained (random
weights): the training step is sabotaged, everything else is the real
pipeline code. Two gates are checked, without moving any alias:

1. The evaluation gate: trained normally (``log_training_run``), it must not
   be registered.
2. Validation against production: registered anyway (tagged ``chaos``), the
   offline KS test and its review (``model.validate.decide``, as ct-model runs
   them) must reject it. The forced version is deleted afterwards.

The third gate, the shadow test, judges a candidate already on staging; it
isn't exercised here because a bad model never gets there.

    uv run python -m chaos.bad_model --raw-root data/raw --output bad-model.json

Needs MLflow with the pipeline account (MLFLOW_TRACKING_URI and friends).
Prints and writes JSON for chaos/run.py to judge.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch
from mlflow import MlflowClient

from feature_store.offline import load_bars
from features.build import build_features
from model import train
from model.dataset import load_raw_bars
from model.labels import LabelConfig
from model.lstm import LSTMConfig, RegimeLSTM
from model.tracking import REGISTERED_MODEL, log_training_run
from model.validate import DEFAULT_THRESHOLD, PRODUCTION, REJECTED, decide, load_version

SEED = 519


def untrained_fit(x_train, y_train, x_val, y_val, config):
    """Stands in for ``train.fit``: a freshly initialised model, never trained."""
    torch.manual_seed(SEED)
    model = RegimeLSTM(
        LSTMConfig(
            n_features=x_train.shape[2],
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout,
        )
    )
    return model.eval(), [{"epoch": 0, "train_loss": 0.0, "val_macro_f1": 0.0}]


def bad_model(raw_root: Path):
    """The real training code with the training step replaced: (result, config, data)."""
    config = train.TrainConfig()
    # A real data record, so validation's review can rebuild the test hours
    # and judge the model on them (the chaos tag marks the run instead).
    as_of = pd.Timestamp.now(tz="UTC").floor("s")
    bars = load_raw_bars(raw_root, as_of=as_of)
    data = {
        "source": "raw_archive",
        "raw_root": str(raw_root),
        "as_of": as_of.isoformat(),
        "first_bar": bars.index[0].isoformat(),
        "last_bar": bars.index[-1].isoformat(),
    }
    real_fit, train.fit = train.fit, untrained_fit
    try:
        result = train.train_model(bars, LabelConfig(), config)
    finally:
        train.fit = real_fit
    return result, config, data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    client = MlflowClient()
    out: dict = {}
    result, config, data = bad_model(args.raw_root)
    out["test_macro_f1"] = result.metrics["model"]["macro_f1"]
    out["baselines"] = {k: v["macro_f1"] for k, v in result.metrics["baselines"].items()}

    with tempfile.TemporaryDirectory() as tmp:
        # Gate 1: logged like any training run; the evaluation gate decides.
        artifact = Path(tmp) / "gated"
        train.save_artifact(result, LabelConfig(), config, artifact, data)
        gated = log_training_run(artifact, result, LabelConfig(), config, data)
        client.set_tag(gated.run_id, "chaos", "bad-model")
        out["gate"] = {
            "registered": gated.model_version is not None,
            "detail": gated.gate_detail,
            "run_id": gated.run_id,
        }
        if gated.model_version is not None:  # it got through: remove it at once
            client.delete_model_version(REGISTERED_MODEL, gated.model_version)

        # Gate 2: forced past the evaluation gate; the offline KS test decides.
        aliases = client.get_registered_model(REGISTERED_MODEL).aliases
        production = aliases.get(PRODUCTION)
        forced_dir = Path(tmp) / "forced"
        train.save_artifact(result, LabelConfig(), config, forced_dir, data)
        forced = log_training_run(forced_dir, result, LabelConfig(), config, data, margin=-1.0)
        client.set_tag(forced.run_id, "chaos", "bad-model")
        version = forced.model_version
        try:
            client.set_model_version_tag(REGISTERED_MODEL, version, "chaos", "bad-model")
            if production is None:
                out["ks"] = {"skipped": "no production model to compare with"}
            else:
                candidate = load_version(client, version, Path(tmp) / "candidate")
                serving = load_version(client, production, Path(tmp) / "production")
                features = build_features(load_bars(args.raw_root))
                status, results, reviewed = decide(
                    candidate,
                    serving,
                    features,
                    training_bars=lambda as_of: load_raw_bars(args.raw_root, as_of=as_of),
                )
                out["ks"] = {
                    "vs_production_version": production,
                    "max_statistic": max(r.statistic for r in results),
                    "threshold": DEFAULT_THRESHOLD,
                    "status": status,
                    "blocked": status == REJECTED,
                    "per_regime": {r.regime: r.statistic for r in results},
                    "review_failed": [c.name for c in reviewed.checks if not c.passed]
                    if reviewed
                    else [],
                    "review_scores": reviewed.scores if reviewed else {},
                }
        finally:
            client.delete_model_version(REGISTERED_MODEL, version)
            out["forced_version_deleted"] = version
        out["aliases_unchanged"] = client.get_registered_model(REGISTERED_MODEL).aliases == aliases

    args.output.write_text(json.dumps(out, indent=2))
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
