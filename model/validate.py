"""Check a registered candidate against production, and promote it to staging.

The offline KS test scores the same recent hours with the candidate and the
model ``production`` points to, and compares the two distributions of each
regime's predicted probability (two-sample Kolmogorov-Smirnov). A large
statistic means the candidate would behave very differently from what's
serving now, which needs a person to look before it's deployed. With no
production model yet, the test is skipped.

On pass (or skip) the ``staging`` alias moves to the candidate, which deploys
it to staging. On failure, the aliases don't change and the command exits 1.
Either way the result is recorded as tags on the model version.

    uv run python -m model.validate --version 7 --raw-root data/raw

Connection settings come from MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME
and MLFLOW_TRACKING_PASSWORD.
"""

import argparse
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from scipy.stats import ks_2samp

from app.predictor import Predictor
from feature_store.offline import load_bars, window_ending_at
from features.build import build_features
from model.dataset import DEFAULT_RAW_ROOT
from model.labels import REGIMES
from model.tracking import MODEL_ARTIFACT_DIR, REGISTERED_MODEL

STAGING, PRODUCTION = "staging", "production"
DEFAULT_THRESHOLD = 0.3  # largest allowed KS statistic per regime
DEFAULT_HOURS = 7 * 24  # score the last week of hours


@dataclass(frozen=True)
class KSResult:
    regime: str
    statistic: float
    pvalue: float


@dataclass(frozen=True)
class Validation:
    version: str
    status: str  # passed, failed or skipped
    production_version: str | None
    hours: int
    threshold: float
    results: tuple[KSResult, ...] = ()

    @property
    def promote(self) -> bool:
        return self.status in ("passed", "skipped")

    @property
    def max_statistic(self) -> float | None:
        return max((r.statistic for r in self.results), default=None)


def load_version(client: MlflowClient, version: str, directory: Path) -> Predictor:
    """Download a registered version's model.pt and load it as serving would."""
    model_version = client.get_model_version(REGISTERED_MODEL, version)
    directory.mkdir(parents=True, exist_ok=True)
    local = mlflow.artifacts.download_artifacts(
        run_id=model_version.run_id, artifact_path=MODEL_ARTIFACT_DIR, dst_path=str(directory)
    )
    return Predictor.load(Path(local) / "model.pt")


def shared_windows(features: pd.DataFrame, models: list[Predictor], hours: int) -> list[np.ndarray]:
    """For each model, its input windows for the recent hours every model can score."""
    ends = features.index[-hours:]
    per_model = [
        {end: window_ending_at(features, end, model.seq_len) for end in ends} for model in models
    ]
    usable = [end for end in ends if all(w[end] is not None for w in per_model)]
    if not usable:
        return [np.empty((0, *model.input_shape)) for model in models]
    return [np.stack([w[end] for end in usable]) for w in per_model]


def ks_test(
    candidate: Predictor, production: Predictor, features: pd.DataFrame, hours: int
) -> tuple[KSResult, ...]:
    """Compare each regime's predicted-probability distribution on the same hours."""
    x_candidate, x_production = shared_windows(features, [candidate, production], hours)
    if len(x_candidate) == 0:
        raise ValueError("No recent hours have complete feature windows to score")
    p_candidate = candidate.predict_proba_batch(x_candidate)
    p_production = production.predict_proba_batch(x_production)
    results = []
    for i, regime in enumerate(REGIMES):
        test = ks_2samp(p_candidate[:, i], p_production[:, i])
        results.append(KSResult(regime, float(test.statistic), float(test.pvalue)))
    return tuple(results)


def validate(
    client: MlflowClient,
    version: str,
    features: pd.DataFrame,
    hours: int = DEFAULT_HOURS,
    threshold: float = DEFAULT_THRESHOLD,
) -> Validation:
    """Run the KS test (unless there's no production model) and move staging on pass."""
    aliases = client.get_registered_model(REGISTERED_MODEL).aliases
    production_version = aliases.get(PRODUCTION)

    if production_version is None:
        result = Validation(version, "skipped", None, hours, threshold)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            candidate = load_version(client, version, Path(tmp) / "candidate")
            production = load_version(client, production_version, Path(tmp) / "production")
            results = ks_test(candidate, production, features, hours)
        passed = all(r.statistic < threshold for r in results)
        result = Validation(
            version, "passed" if passed else "failed", production_version, hours, threshold, results
        )

    tags = {"ks_test": result.status, "ks_threshold": str(threshold), "ks_hours": str(hours)}
    if production_version is not None:
        tags["ks_vs_production_version"] = production_version
        tags["ks_max_statistic"] = f"{result.max_statistic:.4f}"
    for key, value in tags.items():
        client.set_model_version_tag(REGISTERED_MODEL, version, key, value)
    if result.promote:
        client.set_registered_model_alias(REGISTERED_MODEL, STAGING, version)
    return result


def summary(result: Validation) -> str:
    """Markdown for the GitHub job summary."""
    lines = ["## Validation against production", ""]
    if result.status == "skipped":
        lines.append(
            f"No `production` model yet, so the KS test was skipped. "
            f"`staging` now points to version **{result.version}**."
        )
        return "\n".join(lines) + "\n"

    lines += [
        f"Candidate version **{result.version}** vs production version "
        f"**{result.production_version}**, predicted probabilities over the last "
        f"{result.hours} hours. Pass: every KS statistic < {result.threshold}.",
        "",
        "| regime | KS statistic | p-value |",
        "|---|---|---|",
        *(f"| {r.regime} | {r.statistic:.4f} | {r.pvalue:.3g} |" for r in result.results),
        "",
    ]
    if result.promote:
        lines.append(f"**Passed.** `staging` now points to version **{result.version}**.")
    else:
        lines.append(
            "**Blocked.** The candidate's predictions differ too much from production's; "
            "aliases are unchanged. Compare the two runs in MLflow before promoting by hand."
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True, help="registered version to validate")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--coin", default="bitcoin")
    parser.add_argument("--hours", type=int, default=DEFAULT_HOURS)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--summary", type=Path, help="also append the Markdown summary here")
    args = parser.parse_args(argv)

    features = build_features(load_bars(args.raw_root, args.coin))
    result = validate(MlflowClient(), args.version, features, args.hours, args.threshold)

    text = summary(result)
    print(text)
    if args.summary:
        with args.summary.open("a") as f:
            f.write(text)
    return 0 if result.promote else 1


if __name__ == "__main__":
    sys.exit(main())
