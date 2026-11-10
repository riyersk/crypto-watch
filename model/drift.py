"""Input drift: is the last week of live features still like what production was trained on?

Each hour, on the ops instance: for each feature, a two-sample Kolmogorov-Smirnov
statistic between the last 168 hours of features (from the raw archive, as of
now) and the features of the production model's training data, rebuilt exactly
from its MLflow run's lineage (the archive's ``as_of`` and the bars it used).

A feature drifts when its statistic exceeds its threshold, measured from the
archive's own week-to-week variation (``model.drift_thresholds``,
``monitoring/drift_thresholds.json``). It must stay over for several
consecutive hours (DRIFT_REQUIRED_HOURS, default 6) before the ``FeatureDrift``
alert fires, which ``monitor.yml`` turns into a retraining run.

Results go to a metrics file for node_exporter, like the delayed-accuracy job.

    uv run python -m model.drift --root /var/lib/crypto-watch/raw \\
        --state /var/lib/crypto-watch/drift-state.json \\
        --textfile /var/lib/node_exporter/textfile/crypto_watch_drift.prom

MLflow access (read-only ``reader`` account) comes from MLFLOW_TRACKING_URI,
MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD. For the demo,
DRIFT_THRESHOLD_SCALE (default 1) scales every threshold: a small value
injects drift on purpose (docs/ops/monitoring.md).
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from prometheus_client import CollectorRegistry, Gauge, write_to_textfile

from app.checks import ks_statistic
from app.registry import ModelRef, RegistryClient
from feature_store.offline import feature_frame
from features.build import FEATURE_COLUMNS
from model.tracking import REGISTERED_MODEL

LIVE_HOURS = 168
DEFAULT_REQUIRED_HOURS = 6
THRESHOLDS_FILE = Path(__file__).resolve().parent.parent / "monitoring" / "drift_thresholds.json"
SCALE_ENV = "DRIFT_THRESHOLD_SCALE"
REQUIRED_HOURS_ENV = "DRIFT_REQUIRED_HOURS"


@dataclass(frozen=True)
class Reference:
    """Where the production model's training data came from."""

    registry_version: str
    as_of: pd.Timestamp
    first_bar: pd.Timestamp | None = None
    last_bar: pd.Timestamp | None = None
    # When the production version was registered: a model that stays in
    # production for long means every retrain since has been rejected.
    created: pd.Timestamp | None = None


@dataclass
class Drift:
    statistics: dict[str, float]
    thresholds: dict[str, float]
    hours_over: dict[str, int]
    live_hours: int
    reference_rows: int
    newest_hour: pd.Timestamp
    reference: Reference
    required_hours: int = DEFAULT_REQUIRED_HOURS
    drifting: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "model": self.reference.registry_version,
            "trained_as_of": self.reference.as_of.isoformat(),
            "newest_hour": self.newest_hour.isoformat(),
            "live_hours": self.live_hours,
            "reference_rows": self.reference_rows,
            "statistics": {k: round(v, 4) for k, v in self.statistics.items()},
            "thresholds": self.thresholds,
            "hours_over": self.hours_over,
            "required_hours": self.required_hours,
            "drifting": self.drifting,
        }


def production_reference(client: RegistryClient, name: str = REGISTERED_MODEL) -> Reference:
    """The production version's training data, from its run's ``data.*`` parameters.

    Runs trained from a file (before the raw archive) have no ``as_of``; their
    run's start time stands in, with the whole archive up to then.
    """
    version = client.alias_version(ModelRef(name, "production"))
    run = client.run(version["run_id"])
    params = {p["key"]: p["value"] for p in run.get("data", {}).get("params", [])}

    def stamp(key: str) -> pd.Timestamp | None:
        return pd.Timestamp(params[key]).tz_convert("UTC") if key in params else None

    as_of = stamp("data.as_of")
    if as_of is None:
        as_of = pd.Timestamp(int(run["info"]["start_time"]), unit="ms", tz="UTC")
    created = version.get("creation_timestamp")
    return Reference(
        f"{name}/{version['version']}",
        as_of,
        stamp("data.first_bar"),
        stamp("data.last_bar"),
        pd.Timestamp(int(created), unit="ms", tz="UTC") if created is not None else None,
    )


def reference_features(root: Path, coin: str, reference: Reference) -> pd.DataFrame:
    """The training data's features, exactly as training computed them."""
    features = feature_frame(root, coin, as_of=reference.as_of)
    if reference.first_bar is not None:
        features = features[features.index >= reference.first_bar]
    if reference.last_bar is not None:
        features = features[features.index <= reference.last_bar]
    return features


def live_features(root: Path, coin: str, hours: int = LIVE_HOURS) -> pd.DataFrame:
    """Features of the last ``hours`` completed hours, as known now."""
    features = feature_frame(root, coin)
    return features[features.index > features.index.max() - pd.Timedelta(hours=hours)]


def load_thresholds(path: Path = THRESHOLDS_FILE) -> dict[str, float]:
    return {k: float(v) for k, v in json.loads(path.read_text())["thresholds"].items()}


def hours_over(
    over: dict[str, bool], newest_hour: pd.Timestamp, state: dict[str, str]
) -> tuple[dict[str, int], dict[str, str]]:
    """Consecutive hours each feature has been over its threshold, and the new state.

    ``state`` maps a drifting feature to the first hour it was over. A feature
    back under its threshold is dropped, so the count starts again next time.
    """
    new_state, counts = {}, {}
    for feature, is_over in over.items():
        if not is_over:
            counts[feature] = 0
            continue
        since = pd.Timestamp(state.get(feature, newest_hour.isoformat())).tz_convert("UTC")
        since = min(since, newest_hour)
        new_state[feature] = since.isoformat()
        counts[feature] = int((newest_hour - since) / pd.Timedelta(hours=1)) + 1
    return counts, new_state


def measure(
    reference: pd.DataFrame,
    live: pd.DataFrame,
    thresholds: dict[str, float],
    state: dict[str, str],
    ref: Reference,
    scale: float = 1.0,
    required_hours: int = DEFAULT_REQUIRED_HOURS,
) -> tuple[Drift, dict[str, str]]:
    """KS statistic per feature against its (scaled) threshold; returns the result and new state."""
    if reference.empty or live.empty:
        raise ValueError("No reference or live features to compare")
    statistics = {
        f: ks_statistic(reference[f].to_numpy(), live[f].to_numpy()) for f in FEATURE_COLUMNS
    }
    scaled = {f: thresholds[f] * scale for f in FEATURE_COLUMNS}
    newest = live.index.max()
    counts, new_state = hours_over(
        {f: statistics[f] > scaled[f] for f in FEATURE_COLUMNS}, newest, state
    )
    drift = Drift(
        statistics,
        scaled,
        counts,
        len(live),
        len(reference),
        newest,
        ref,
        required_hours,
        sorted(f for f, n in counts.items() if n >= required_hours),
    )
    return drift, new_state


def write_metrics(drift: Drift, path: Path, now: pd.Timestamp) -> None:
    registry = CollectorRegistry()

    def gauge(name: str, doc: str, labels: tuple[str, ...] = ()) -> Gauge:
        return Gauge(name, doc, list(labels), registry=registry)

    ks = gauge(
        "crypto_watch_feature_drift_ks", "KS statistic vs training, last 168 h.", ("feature",)
    )
    threshold = gauge("crypto_watch_feature_drift_threshold", "Drift threshold.", ("feature",))
    over = gauge(
        "crypto_watch_feature_drift_hours", "Consecutive hours over the threshold.", ("feature",)
    )
    for feature in FEATURE_COLUMNS:
        ks.labels(feature).set(drift.statistics[feature])
        threshold.labels(feature).set(drift.thresholds[feature])
        over.labels(feature).set(drift.hours_over[feature])
    gauge("crypto_watch_drift_required_hours", "Hours over before FeatureDrift fires.").set(
        drift.required_hours
    )
    gauge("crypto_watch_drift_live_hours", "Live hours compared.").set(drift.live_hours)
    gauge(
        "crypto_watch_drift_reference_info",
        "The production model whose training data is the reference (value always 1).",
        ("registry_version",),
    ).labels(drift.reference.registry_version).set(1)
    if drift.reference.created is not None:
        gauge(
            "crypto_watch_production_model_created_timestamp_seconds",
            "When the production model version was registered (Unix time).",
        ).set(drift.reference.created.timestamp())
    gauge(
        "crypto_watch_drift_last_run_timestamp_seconds", "When this job last ran (Unix time)."
    ).set(now.timestamp())
    path.parent.mkdir(parents=True, exist_ok=True)
    write_to_textfile(str(path), registry)


def read_state(path: Path, registry_version: str) -> dict[str, str]:
    """Hours-over state, reset when production changes (a new reference).

    A missing, empty or damaged file counts as nothing over yet: the counts
    start again rather than the job failing.
    """
    try:
        saved = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(saved, dict) or saved.get("model") != registry_version:
        return {}
    since = saved.get("since", {})
    return since if isinstance(since, dict) else {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coin", default="bitcoin")
    parser.add_argument("--root", type=Path, required=True, help="raw archive")
    parser.add_argument("--state", type=Path, required=True, help="hours-over state file")
    parser.add_argument("--textfile", type=Path, help="write Prometheus metrics here")
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS_FILE)
    args = parser.parse_args(argv)

    scale = float(os.environ.get(SCALE_ENV) or 1)
    required = int(os.environ.get(REQUIRED_HOURS_ENV) or DEFAULT_REQUIRED_HOURS)
    ref = production_reference(RegistryClient.from_env())
    drift, state = measure(
        reference_features(args.root, args.coin, ref),
        live_features(args.root, args.coin),
        load_thresholds(args.thresholds),
        read_state(args.state, ref.registry_version),
        ref,
        scale,
        required,
    )
    args.state.parent.mkdir(parents=True, exist_ok=True)
    args.state.write_text(json.dumps({"model": ref.registry_version, "since": state}))
    if args.textfile:
        write_metrics(drift, args.textfile, pd.Timestamp.now(tz="UTC"))
    print(json.dumps(drift.to_dict()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
