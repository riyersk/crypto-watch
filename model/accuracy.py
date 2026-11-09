"""Delayed accuracy: score production's logged predictions once their outcome is known.

A prediction for hour H is about the return from H to H+6 hours, so it can be
judged from hour H+6 on. This job reads production's prediction log
(``app.predictions``) and the raw archive, labels each resolvable hour with
the training label code, and compares, over the last 7 days of resolved hours:

- the model's macro-F1 (accuracy alone is misleading: always "flat" scores ~80%)
- the persistence baseline's macro-F1 on the same hours (the last 6 hours' regime repeats)

Results go to a Prometheus text file that node_exporter serves (textfile
collector), and to stdout. It runs hourly on the ops instance:

    uv run python -m model.accuracy --root /var/lib/crypto-watch/raw \\
        --textfile /var/lib/node_exporter/textfile/crypto_watch_accuracy.prom

Needs REDIS_URL (the prediction log) and a local raw archive.
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from prometheus_client import CollectorRegistry, Gauge, write_to_textfile

from app.live import store_from_env
from app.predictions import PredictionLog, PredictionRecord
from feature_store.offline import load_bars
from model.evaluate import evaluate, persistence
from model.labels import REGIMES, LabelConfig, make_labels

WINDOW = pd.Timedelta(days=7)
ENV = "production"


@dataclass(frozen=True)
class Accuracy:
    logged: int  # predictions in the log
    failed: int  # logged hours where the model failed to score
    resolved: int  # hours in the window with a known outcome
    newest_resolved: pd.Timestamp | None
    model_macro_f1: float | None
    persistence_macro_f1: float | None
    model_versions: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        data = asdict(self)
        data["newest_resolved"] = self.newest_resolved.isoformat() if self.newest_resolved else None
        data["model_versions"] = list(self.model_versions)
        return data


def resolve(
    records: list[PredictionRecord],
    close: pd.Series,
    config: LabelConfig | None = None,
    window: pd.Timedelta = WINDOW,
) -> Accuracy:
    """Compare the logged predictions with what happened, over the newest ``window``."""
    config = config or LabelConfig()
    labels = make_labels(close, config)
    past_returns = close / close.shift(config.horizon_bars) - 1

    scored = [r for r in records if r.score.probabilities is not None]
    resolvable = [
        r
        for r in scored
        if r.bar_time in labels.index and pd.notna(past_returns.get(r.bar_time, np.nan))
    ]
    if not resolvable:
        return Accuracy(len(records), len(records) - len(scored), 0, None, None, None)

    newest = max(r.bar_time for r in resolvable)
    recent = [r for r in resolvable if r.bar_time > newest - window]
    hours = pd.DatetimeIndex([r.bar_time for r in recent])
    y_true = labels.loc[hours].to_numpy()
    y_model = np.array(
        [REGIMES.index(max(r.score.probabilities, key=r.score.probabilities.get)) for r in recent]
    )
    y_persistence = persistence(past_returns.loc[hours], config.threshold)
    versions = tuple(sorted({r.score.registry_version or r.score.model_version for r in recent}))
    return Accuracy(
        logged=len(records),
        failed=len(records) - len(scored),
        resolved=len(recent),
        newest_resolved=newest,
        model_macro_f1=evaluate(y_true, y_model)["macro_f1"],
        persistence_macro_f1=evaluate(y_true, y_persistence)["macro_f1"],
        model_versions=versions,
    )


def write_metrics(result: Accuracy, path: Path, now: pd.Timestamp) -> None:
    """Write the result for node_exporter's textfile collector (atomically)."""
    registry = CollectorRegistry()
    labels = ["env"]

    def gauge(name: str, doc: str, extra: list[str] | None = None) -> Gauge:
        return Gauge(name, doc, labels + (extra or []), registry=registry)

    f1 = gauge(
        "crypto_watch_macro_f1",
        "Rolling 7-day macro-F1 on resolved hours, for the model and the persistence baseline.",
        ["predictor"],
    )
    if result.model_macro_f1 is not None:
        f1.labels(ENV, "model").set(result.model_macro_f1)
        f1.labels(ENV, "persistence").set(result.persistence_macro_f1)
    gauge("crypto_watch_resolved_hours", "Resolved hours in the 7-day window.").labels(ENV).set(
        result.resolved
    )
    gauge("crypto_watch_logged_predictions", "Predictions in the log (14 days kept).").labels(
        ENV
    ).set(result.logged)
    gauge("crypto_watch_failed_predictions", "Logged hours where the model failed.").labels(
        ENV
    ).set(result.failed)
    if result.newest_resolved is not None:
        gauge(
            "crypto_watch_newest_resolved_timestamp_seconds", "Newest resolved hour (Unix time)."
        ).labels(ENV).set(result.newest_resolved.timestamp())
    gauge(
        "crypto_watch_accuracy_last_run_timestamp_seconds", "When this job last ran (Unix time)."
    ).labels(ENV).set(now.timestamp())
    path.parent.mkdir(parents=True, exist_ok=True)
    write_to_textfile(str(path), registry)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coin", default="bitcoin")
    parser.add_argument("--root", type=Path, required=True, help="raw archive")
    parser.add_argument("--textfile", type=Path, help="write Prometheus metrics here")
    args = parser.parse_args(argv)

    store = store_from_env()
    if store is None:
        print("REDIS_URL is not set", file=sys.stderr)
        return 1
    records = PredictionLog(store.client).read(args.coin)
    close = load_bars(args.root, args.coin)["price"]
    result = resolve(records, close)
    if args.textfile:
        write_metrics(result, args.textfile, pd.Timestamp.now(tz="UTC"))
    print(json.dumps(result.to_dict()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
