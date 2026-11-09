"""Measure how far each feature's week normally moves, to set the drift thresholds.

For every day in the archive with enough history, compare that day's last 168
hours of features with the ``--reference-days`` before them (two-sample KS, as
``model.drift`` does live), and set each feature's threshold at a high quantile
of those statistics. A live statistic above it is larger than almost every
week the archive has seen, relative to its recent past.

    uv run python -m model.drift_thresholds --raw-root data/raw

Writes ``monitoring/drift_thresholds.json`` with the thresholds and how they
were measured (data as of, range, number of weeks, quantile), so they can be
measured again from the same data. Commit the file; the drift job reads it.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from app.checks import ks_statistic
from feature_store.offline import feature_frame
from features.build import FEATURE_COLUMNS
from model.drift import LIVE_HOURS, THRESHOLDS_FILE

DEFAULT_REFERENCE_DAYS = 60
DEFAULT_QUANTILE = 0.95
MIN_COVERAGE = 0.9  # share of hours a window must have to be used
MIN_WEEKS = 10
STEP = pd.Timedelta(days=1)  # one window per day


def weekly_statistics(
    features: pd.DataFrame,
    reference_days: int = DEFAULT_REFERENCE_DAYS,
    window_hours: int = LIVE_HOURS,
    step: pd.Timedelta = STEP,
) -> pd.DataFrame:
    """KS statistic per feature for each window end: its last week vs the days before."""
    window = pd.Timedelta(hours=window_hours)
    reference_span = pd.Timedelta(days=reference_days)
    first_end = features.index.min() + reference_span + window
    rows = {}
    for end in pd.date_range(first_end, features.index.max(), freq=step):
        live = features[(features.index > end - window) & (features.index <= end)]
        ref = features[
            (features.index > end - window - reference_span) & (features.index <= end - window)
        ]
        if len(live) < MIN_COVERAGE * window_hours:
            continue
        if len(ref) < MIN_COVERAGE * reference_days * 24:
            continue
        rows[end] = {
            f: ks_statistic(ref[f].to_numpy(), live[f].to_numpy()) for f in FEATURE_COLUMNS
        }
    return pd.DataFrame.from_dict(rows, orient="index", columns=FEATURE_COLUMNS)


def thresholds(statistics: pd.DataFrame, quantile: float = DEFAULT_QUANTILE) -> dict[str, float]:
    if len(statistics) < MIN_WEEKS:
        raise ValueError(
            f"Only {len(statistics)} windows with enough history; need at least {MIN_WEEKS}"
        )
    return {f: round(float(np.quantile(statistics[f], quantile)), 4) for f in FEATURE_COLUMNS}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--coin", default="bitcoin")
    parser.add_argument("--as-of", type=pd.Timestamp, help="archive as of (default: now)")
    parser.add_argument("--reference-days", type=int, default=DEFAULT_REFERENCE_DAYS)
    parser.add_argument("--quantile", type=float, default=DEFAULT_QUANTILE)
    parser.add_argument("--output", type=Path, default=THRESHOLDS_FILE)
    args = parser.parse_args(argv)

    as_of = (args.as_of or pd.Timestamp.now(tz="UTC")).floor("s")
    features = feature_frame(args.raw_root, args.coin, as_of=as_of)
    statistics = weekly_statistics(features, args.reference_days)
    try:
        measured = thresholds(statistics, args.quantile)
    except ValueError as err:
        print(err, file=sys.stderr)
        return 1

    result = {
        "thresholds": measured,
        "measured": {
            "coin": args.coin,
            "archive_as_of": as_of.isoformat(),
            "features_from": features.index.min().isoformat(),
            "features_to": features.index.max().isoformat(),
            "window_hours": LIVE_HOURS,
            "reference_days": args.reference_days,
            "windows": len(statistics),
            "quantile": args.quantile,
            "median": {f: round(float(statistics[f].median()), 4) for f in FEATURE_COLUMNS},
            "max": {f: round(float(statistics[f].max()), 4) for f in FEATURE_COLUMNS},
        },
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{len(statistics)} windows; thresholds at the {args.quantile:.0%} quantile:")
    for f in FEATURE_COLUMNS:
        print(f"  {f:15} {measured[f]:.4f}  (median {result['measured']['median'][f]:.4f})")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
