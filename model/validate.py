"""Check a registered candidate against production, and promote it to staging.

The offline KS test scores the same recent hours with the candidate and the
model ``production`` points to, and compares the two distributions of each
regime's predicted probability (two-sample Kolmogorov-Smirnov). Two models
trained the same way differ by some amount from training noise alone
(``model.ks_noise`` measures it), so the threshold sits just above that noise:

- **Within the noise**, the candidate behaves like production with more data:
  it passes.
- **Beyond it**, the candidate really behaves differently. That can be a
  better model or a broken one, and KS can't tell which, so an automatic
  review decides:
    - sanity: it doesn't predict one regime nearly all the time, and it was
      trained on about as much data as production
    - head-to-head: on the candidate's test hours that neither model trained
      on, it beats persistence and isn't worse than production by more than
      the measured training noise in macro-F1
  Passing the review promotes it like a pass, tagged so the shadow test
  doesn't check the same KS difference again; failing rejects it. A rejection
  is safe: production keeps its model.

With no production model yet, the test is skipped. Every outcome is recorded
as tags on the model version.

A candidate that passes doesn't replace one still in its shadow test (cd-model):
it's tagged ``queued`` and ``staging`` stays, so retraining daily can't keep
restarting a shadow test that needs a day or more. The next retrain after that
candidate is decided becomes the candidate.

    uv run python -m model.validate --version 7 --raw-root data/raw

Connection settings come from MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME
and MLFLOW_TRACKING_PASSWORD.
"""

import argparse
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from mlflow import MlflowClient
from scipy.stats import ks_2samp

from app.predictor import Predictor
from feature_store.offline import load_bars, window_ending_at
from features.build import build_features
from model.dataset import DEFAULT_RAW_ROOT, load_raw_bars, make_dataset
from model.evaluate import evaluate, persistence
from model.labels import REGIMES, LabelConfig
from model.sequences import make_windows, time_split
from model.tracking import MODEL_ARTIFACT_DIR, REGISTERED_MODEL

STAGING, PRODUCTION = "staging", "production"
DEFAULT_HOURS = 7 * 24  # score the last week of hours
# Measured with model.ks_noise for 5-member ensembles (monitoring/ks_noise.json; see
# docs/ops/retraining.md): equivalent models differed by up to 0.53 KS and 0.063 macro-F1.
DEFAULT_THRESHOLD = 0.6  # largest KS statistic per regime that counts as training noise
DEFAULT_F1_MARGIN = 0.07  # how much lower than production's macro-F1 still counts as equal
# The review's sanity limits, the same as the shadow test's class-share check.
MAX_SHARE = 0.9  # largest share of hours one regime may get...
SHARE_MARGIN = 0.1  # ...unless production's share of that regime is within this
MIN_TRAIN_RATIO = 0.95  # training examples, compared with production's
MIN_REVIEW_HOURS = 48  # fresh hours the head-to-head needs

PASSED, ACCEPTED, REJECTED, SKIPPED = "passed", "accepted_after_review", "rejected", "skipped"


@dataclass(frozen=True)
class KSResult:
    regime: str
    statistic: float
    pvalue: float


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class Review:
    checks: tuple[Check, ...]
    scores: dict[str, float] = field(default_factory=dict)  # macro-F1 on the fresh hours
    hours: int = 0

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)


@dataclass(frozen=True)
class Validation:
    version: str
    status: str  # passed, accepted_after_review, rejected or skipped
    production_version: str | None
    hours: int
    threshold: float
    results: tuple[KSResult, ...] = ()
    review: Review | None = None
    queued_behind: str | None = None  # passed, but staging's candidate is mid shadow test

    @property
    def promote(self) -> bool:
        return self.status in (PASSED, ACCEPTED, SKIPPED)

    @property
    def max_statistic(self) -> float | None:
        return max((r.statistic for r in self.results), default=None)


@dataclass(frozen=True)
class Model:
    """A registered version: the predictor serving would load, and the saved artifact."""

    predictor: Predictor
    artifact: dict


def load_version(client: MlflowClient, version: str, directory: Path) -> Model:
    """Download a registered version's model.pt and load it as serving would."""
    model_version = client.get_model_version(REGISTERED_MODEL, version)
    directory.mkdir(parents=True, exist_ok=True)
    local = mlflow.artifacts.download_artifacts(
        run_id=model_version.run_id, artifact_path=MODEL_ARTIFACT_DIR, dst_path=str(directory)
    )
    path = Path(local) / "model.pt"
    return Model(Predictor.load(path), torch.load(path, weights_only=True))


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


def recent_probabilities(
    candidate: Predictor, production: Predictor, features: pd.DataFrame, hours: int
) -> tuple[np.ndarray, np.ndarray]:
    """Both models' predicted probabilities for the same recent hours."""
    x_candidate, x_production = shared_windows(features, [candidate, production], hours)
    if len(x_candidate) == 0:
        raise ValueError("No recent hours have complete feature windows to score")
    return candidate.predict_proba_batch(x_candidate), production.predict_proba_batch(x_production)


def ks_test(p_candidate: np.ndarray, p_production: np.ndarray) -> tuple[KSResult, ...]:
    """Compare each regime's predicted-probability distribution on the same hours."""
    results = []
    for i, regime in enumerate(REGIMES):
        test = ks_2samp(p_candidate[:, i], p_production[:, i])
        results.append(KSResult(regime, float(test.statistic), float(test.pvalue)))
    return tuple(results)


def shares(probabilities: np.ndarray) -> np.ndarray:
    """Each regime's share of the hours, by most likely regime."""
    counts = np.bincount(probabilities.argmax(axis=1), minlength=len(REGIMES))
    return counts / max(len(probabilities), 1)


def share_check(p_candidate: np.ndarray, p_production: np.ndarray) -> Check:
    """Not one regime nearly all the time, unless production does the same."""
    candidate, production = shares(p_candidate), shares(p_production)
    worst = int(candidate.argmax())
    passed = candidate[worst] <= MAX_SHARE or candidate[worst] <= production[worst] + SHARE_MARGIN
    detail = (
        f"{REGIMES[worst]} {candidate[worst]:.0%} of recent hours "
        f"(production {production[worst]:.0%}; limit {MAX_SHARE:.0%}, "
        f"or within {SHARE_MARGIN:.0%} of production)"
    )
    return Check("class_share", passed, detail)


def data_check(candidate: dict, production: dict) -> Check:
    """Trained on about as much data as production: much less suggests an archive problem."""
    try:
        ours = candidate["metrics"]["samples"]["train"]
        theirs = production["metrics"]["samples"]["train"]
    except (KeyError, TypeError):
        return Check("training_data", False, "training sample counts not recorded")
    ratio = ours / theirs
    detail = f"{ours} training examples, {ratio:.0%} of production's {theirs}"
    return Check(
        "training_data", ratio >= MIN_TRAIN_RATIO, f"{detail} (at least {MIN_TRAIN_RATIO:.0%})"
    )


def fresh_hours(
    candidate: Model, production: Model, bars: pd.DataFrame
) -> tuple[pd.DatetimeIndex, np.ndarray, pd.DataFrame, LabelConfig]:
    """The candidate's test hours that neither model trained on, with their true regimes.

    The candidate held its test split out. Production was trained earlier, so
    it never saw those hours either; restricting them to hours after the start
    of production's own test split also keeps out its validation hours, which
    chose its stopping epoch.
    """
    label_config = LabelConfig(**candidate.artifact["label_config"])
    features, labels = make_dataset(bars, label_config)
    seq_len = candidate.predictor.seq_len
    _, y, times = make_windows(features, labels, seq_len)
    _, _, test = time_split(times, embargo=pd.Timedelta(hours=label_config.horizon_bars))
    hours, truth = times[test], y[test]
    period = (production.artifact.get("metrics") or {}).get("test_period")
    if period:
        keep = hours >= pd.Timestamp(period[0])
        hours, truth = hours[keep], truth[keep]
    return hours, truth, features, label_config


def head_to_head(
    candidate: Model, production: Model, bars: pd.DataFrame, f1_margin: float
) -> tuple[list[Check], dict[str, float], int]:
    """Macro-F1 of the candidate, production and persistence on the same fresh hours."""
    hours, truth, features, label_config = fresh_hours(candidate, production, bars)
    rows, y_true = [], []
    for hour, label in zip(hours, truth, strict=True):
        windows = [
            window_ending_at(features, hour, m.predictor.seq_len) for m in (candidate, production)
        ]
        if all(w is not None for w in windows):
            rows.append((hour, windows))
            y_true.append(label)
    if len(rows) < MIN_REVIEW_HOURS:
        detail = f"{len(rows)} fresh hours that neither model trained on (need {MIN_REVIEW_HOURS})"
        return [Check("head_to_head", False, detail)], {}, len(rows)

    y_true = np.asarray(y_true)
    predicted = {
        name: model.predictor.predict_proba_batch(np.stack([w[i] for _, w in rows])).argmax(axis=1)
        for i, (name, model) in enumerate((("candidate", candidate), ("production", production)))
    }
    h = label_config.horizon_bars
    past = (bars.price / bars.price.shift(h) - 1).reindex(pd.DatetimeIndex([t for t, _ in rows]))
    predicted["persistence"] = persistence(past, label_config.threshold)
    scores = {name: evaluate(y_true, p)["macro_f1"] for name, p in predicted.items()}

    ours, theirs, baseline = scores["candidate"], scores["production"], scores["persistence"]
    checks = [
        Check(
            "beats_persistence",
            ours > baseline,
            f"macro-F1 {ours:.3f} vs persistence {baseline:.3f} over {len(rows)} fresh hours",
        ),
        Check(
            "vs_production",
            ours >= theirs - f1_margin,
            f"macro-F1 {ours:.3f} vs production {theirs:.3f} "
            f"(may be at most {f1_margin:g} lower: training noise)",
        ),
    ]
    return checks, scores, len(rows)


def review(
    candidate: Model,
    production: Model,
    p_candidate: np.ndarray,
    p_production: np.ndarray,
    training_bars: Callable[[pd.Timestamp], pd.DataFrame] | None,
    f1_margin: float,
) -> Review:
    """Decide a candidate whose predictions differ from production's beyond training noise."""
    checks = [
        share_check(p_candidate, p_production),
        data_check(candidate.artifact, production.artifact),
    ]
    data = candidate.artifact.get("data") or {}
    if training_bars is None or data.get("source") != "raw_archive" or "as_of" not in data:
        checks.append(
            Check("head_to_head", False, "the candidate's training data can't be rebuilt")
        )
        return Review(tuple(checks))
    bars = training_bars(pd.Timestamp(data["as_of"]))
    compared, scores, hours = head_to_head(candidate, production, bars, f1_margin)
    return Review(tuple(checks + compared), scores, hours)


def decide(
    candidate: Model,
    production: Model,
    features: pd.DataFrame,
    hours: int = DEFAULT_HOURS,
    threshold: float = DEFAULT_THRESHOLD,
    training_bars: Callable[[pd.Timestamp], pd.DataFrame] | None = None,
    f1_margin: float = DEFAULT_F1_MARGIN,
) -> tuple[str, tuple[KSResult, ...], Review | None]:
    """The KS test, then the review if the difference is beyond training noise."""
    p_candidate, p_production = recent_probabilities(
        candidate.predictor, production.predictor, features, hours
    )
    results = ks_test(p_candidate, p_production)
    if all(r.statistic < threshold for r in results):
        return PASSED, results, None
    reviewed = review(candidate, production, p_candidate, p_production, training_bars, f1_margin)
    return (ACCEPTED if reviewed.passed else REJECTED), results, reviewed


def undecided_candidate(client: MlflowClient, aliases: dict[str, str]) -> str | None:
    """The version on staging if its way to production isn't decided yet, else None.

    Decided means its staging check or shadow test failed, or it has a
    promotion result. A passed shadow test still waits for its promotion.
    """
    staging = aliases.get(STAGING)
    if staging is None or staging == aliases.get(PRODUCTION):
        return None
    tags = client.get_model_version(REGISTERED_MODEL, staging).tags
    decided = (
        tags.get("staging_check") == "failed"
        or tags.get("shadow_test") == "failed"
        or "promotion" in tags
    )
    return None if decided else staging


def validate(
    client: MlflowClient,
    version: str,
    features: pd.DataFrame,
    hours: int = DEFAULT_HOURS,
    threshold: float = DEFAULT_THRESHOLD,
    training_bars: Callable[[pd.Timestamp], pd.DataFrame] | None = None,
    f1_margin: float = DEFAULT_F1_MARGIN,
) -> Validation:
    """Run the KS test (and the review if needed) and move staging if the candidate passes.

    ``training_bars(as_of)`` returns the raw archive's bars as of a time, to
    rebuild the candidate's test hours for the review.
    """
    aliases = client.get_registered_model(REGISTERED_MODEL).aliases
    production_version = aliases.get(PRODUCTION)

    if production_version is None:
        result = Validation(version, SKIPPED, None, hours, threshold)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            candidate = load_version(client, version, Path(tmp) / "candidate")
            production = load_version(client, production_version, Path(tmp) / "production")
            status, results, reviewed = decide(
                candidate, production, features, hours, threshold, training_bars, f1_margin
            )
        result = Validation(
            version, status, production_version, hours, threshold, results, reviewed
        )

    tags = {"ks_test": result.status, "ks_threshold": str(threshold), "ks_hours": str(hours)}
    if production_version is not None:
        tags["ks_vs_production_version"] = production_version
        tags["ks_max_statistic"] = f"{result.max_statistic:.4f}"
    if result.review is not None:
        tags["review_failed"] = ",".join(c.name for c in result.review.checks if not c.passed)
        tags["review_hours"] = str(result.review.hours)
        for name, score in result.review.scores.items():
            tags[f"review_{name}_macro_f1"] = f"{score:.4f}"
    waiting = undecided_candidate(client, aliases) if result.promote else None
    if waiting is not None and waiting != version:
        tags["queued"] = waiting
        result = replace(result, queued_behind=waiting)
    for key, value in tags.items():
        client.set_model_version_tag(REGISTERED_MODEL, version, key, value)
    if result.promote and result.queued_behind is None:
        client.set_registered_model_alias(REGISTERED_MODEL, STAGING, version)
    return result


def staging_line(result: Validation) -> str:
    if result.queued_behind is not None:
        return (
            f"**Queued:** `staging` stays on version **{result.queued_behind}**, whose shadow "
            "test isn't decided yet, so it isn't restarted. The first retrain after that "
            "becomes the next candidate."
        )
    return f"`staging` now points to version **{result.version}**."


def summary(result: Validation) -> str:
    """Markdown for the GitHub job summary."""
    lines = ["## Validation against production", ""]
    if result.status == SKIPPED:
        lines.append("No `production` model yet, so the KS test was skipped.")
        return "\n".join([*lines, "", staging_line(result)]) + "\n"

    lines += [
        f"Candidate version **{result.version}** vs production version "
        f"**{result.production_version}**, predicted probabilities over the last "
        f"{result.hours} hours. Within training noise: every KS statistic < {result.threshold}.",
        "",
        "| regime | KS statistic |",
        "|---|---|",
        *(f"| {r.regime} | {r.statistic:.4f} |" for r in result.results),
        "",
        "No p-values: consecutive hours are strongly correlated, so a KS test's p-value "
        "would treat them as far more evidence than they are.",
        "",
    ]
    if result.review is not None:
        lines += [
            "The difference is beyond training noise, so the candidate was reviewed:",
            "",
            "| check | result | detail |",
            "|---|---|---|",
            *(
                f"| {c.name} | {'pass' if c.passed else '**fail**'} | {c.detail} |"
                for c in result.review.checks
            ),
            "",
        ]
    if result.status == PASSED:
        lines.append(f"**Passed.** {staging_line(result)}")
    elif result.status == ACCEPTED:
        lines.append(
            "**Accepted after review:** different from production, and at least as good on "
            f"hours neither model trained on. {staging_line(result)} The shadow test won't "
            "check this KS difference again."
        )
    else:
        lines.append(
            "**Rejected.** The review failed, so the aliases are unchanged and production "
            "keeps its model."
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True, help="registered version to validate")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--coin", default="bitcoin")
    parser.add_argument("--hours", type=int, default=DEFAULT_HOURS)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--f1-margin", type=float, default=DEFAULT_F1_MARGIN)
    parser.add_argument("--summary", type=Path, help="also append the Markdown summary here")
    args = parser.parse_args(argv)

    features = build_features(load_bars(args.raw_root, args.coin))
    result = validate(
        MlflowClient(),
        args.version,
        features,
        args.hours,
        args.threshold,
        training_bars=lambda as_of: load_raw_bars(args.raw_root, args.coin, as_of),
        f1_margin=args.f1_margin,
    )

    text = summary(result)
    print(text)
    if args.summary:
        with args.summary.open("a") as f:
            f.write(text)
    return 0 if result.promote else 1


if __name__ == "__main__":
    sys.exit(main())
