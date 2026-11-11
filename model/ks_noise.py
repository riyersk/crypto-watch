"""Measure training noise: how much equivalent models differ, for the KS gate's settings.

``model.validate`` compares a retrained candidate with production. Two models
trained on the same data with the same code still differ, from the random
seed alone: initial weights, batch order, and which epoch early stopping
keeps. This measures that floor. It trains the model several times on exactly
the same data (one ``--as-of``), changing only the seeds (each model's members
get their own, never shared with another model), then for every pair:

- the KS statistic per regime, on the same recent hours ``model.validate``
  scores (the last week before ``as_of``)
- the difference in test macro-F1 (every model has the same test split)
- decision agreement: the share of those hours where both pick the same regime

The results set the gate's KS threshold, the macro-F1 margin of its
head-to-head review, and the shadow test's minimum agreement, as recorded in
docs/ops/retraining.md:

    uv run python -m model.ks_noise --as-of 2026-11-10T02:00Z --models 6 \\
        --output monitoring/ks_noise.json

Measure again when the model, the features or the amount of data change
substantially.
"""

import argparse
import itertools
import json
import math
import platform
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp

from app.predictor import Predictor
from features.build import build_features
from model.dataset import DEFAULT_RAW_ROOT, load_raw_bars, utc_timestamp
from model.labels import REGIMES, LabelConfig
from model.train import TrainConfig, save_artifact, train_model
from model.validate import DEFAULT_HOURS, shared_windows

DEFAULT_MODELS = 6
SEED_SPACING = 1000  # model k's members use seeds k * 1000 + 0, 1, ...
KS_MARGIN = 0.05  # added to the largest equivalent pair, then rounded up to a multiple of it
SHADOW_SAMPLE_HOURS = 24  # the shadow test decides on as few as this many hours


def spread(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "min": float(array.min()),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
    }


def round_up(value: float, step: float) -> float:
    return round(math.ceil(round(value / step, 9)) * step, 10)


def round_down(value: float, step: float) -> float:
    return round(math.floor(round(value / step, 9)) * step, 10)


def min_agreement(lowest: float, scored: int, hours: int = SHADOW_SAMPLE_HOURS) -> float:
    """The shadow test's limit: the lowest agreement between equivalent models,
    less two standard errors of an ``hours``-hour sample, rounded down to 0.05.

    Agreement seen in every one of ``scored`` hours doesn't mean the models
    never disagree: the error uses at least the rule-of-three bound, 3 in
    ``scored`` hours, so a perfect measurement can't demand perfection live.
    """
    p = min(lowest, 1 - 3 / scored)
    error = math.sqrt(p * (1 - p) / hours)
    return max(0.0, round_down(lowest - 2 * error, 0.05))


def measure(
    bars: pd.DataFrame,
    seeds: list[int],
    hours: int = DEFAULT_HOURS,
    config: TrainConfig | None = None,
    label_config: LabelConfig | None = None,
) -> dict:
    """Train one model per first seed on ``bars`` and compare every pair of them."""
    config = config or TrainConfig()
    label_config = label_config or LabelConfig()
    features = build_features(bars)
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        for seed in seeds:
            seeded = replace(config, seed=seed)
            result = train_model(bars, label_config, seeded)
            path = save_artifact(result, label_config, seeded, Path(tmp) / str(seed))
            runs.append((seed, result, Predictor.load(path)))
            print(
                f"model {seed}: test macro-F1 {result.metrics['model']['macro_f1']:.4f}, "
                f"{result.metrics['epochs_trained']} epochs",
                file=sys.stderr,
            )

    windows = shared_windows(features, [p for _, _, p in runs], hours)
    probabilities = [p.predict_proba_batch(x) for (_, _, p), x in zip(runs, windows, strict=True)]
    f1 = {seed: result.metrics["model"]["macro_f1"] for seed, result, _ in runs}

    pairs = []
    for (a, pa), (b, pb) in itertools.combinations(zip(seeds, probabilities, strict=True), 2):
        ks = {
            regime: float(ks_2samp(pa[:, i], pb[:, i]).statistic)
            for i, regime in enumerate(REGIMES)
        }
        pairs.append(
            {
                "seeds": [a, b],
                "ks": ks,
                "max_ks": max(ks.values()),
                "macro_f1_difference": abs(f1[a] - f1[b]),
                "agreement": float(np.mean(pa.argmax(axis=1) == pb.argmax(axis=1))),
            }
        )

    largest_ks = max(p["max_ks"] for p in pairs)
    largest_f1 = max(p["macro_f1_difference"] for p in pairs)
    lowest_agreement = min(p["agreement"] for p in pairs)
    return {
        "as_of": bars.index[-1].isoformat(),
        "seeds": seeds,
        "hours_scored": int(len(windows[0])),
        "samples": runs[0][1].metrics["samples"],
        "test_period": runs[0][1].metrics["test_period"],
        "device": config.device,
        "members": config.ensemble,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "test_macro_f1": {str(seed): value for seed, value in f1.items()},
        "ks": {regime: spread([p["ks"][regime] for p in pairs]) for regime in REGIMES},
        "max_ks": spread([p["max_ks"] for p in pairs]),
        "macro_f1_difference": spread([p["macro_f1_difference"] for p in pairs]),
        "agreement": spread([p["agreement"] for p in pairs]),
        "suggested": {
            "ks_threshold": round_up(largest_ks + KS_MARGIN, KS_MARGIN),
            "macro_f1_margin": round_up(largest_f1, 0.01),
            "shadow_min_agreement": min_agreement(lowest_agreement, len(windows[0])),
            "rule": (
                "KS threshold: the largest equivalent pair plus "
                f"{KS_MARGIN}, rounded up to a multiple of {KS_MARGIN}. "
                "Macro-F1 margin: the largest difference between equivalent models, "
                "rounded up to 0.01. Shadow minimum agreement: the lowest agreement "
                f"between equivalent models, less two standard errors of a "
                f"{SHADOW_SAMPLE_HOURS}-hour sample, rounded down to 0.05."
            ),
        },
        "pairs": pairs,
    }


def report(result: dict) -> str:
    lines = [
        f"{len(result['seeds'])} models of {result['members']} members, as of {result['as_of']}, "
        f"{result['hours_scored']} hours scored, {len(result['pairs'])} pairs",
        "",
        f"{'':22}{'min':>8}{'median':>8}{'p95':>8}{'max':>8}",
    ]
    rows = {f"KS {r}": result["ks"][r] for r in REGIMES}
    rows["KS, largest regime"] = result["max_ks"]
    rows["|macro-F1 difference|"] = result["macro_f1_difference"]
    rows["decision agreement"] = result["agreement"]
    for name, s in rows.items():
        lines.append(
            f"{name:22}{s['min']:>8.3f}{s['median']:>8.3f}{s['p95']:>8.3f}{s['max']:>8.3f}"
        )
    suggested = result["suggested"]
    lines += [
        "",
        f"Suggested KS threshold {suggested['ks_threshold']}, "
        f"macro-F1 margin {suggested['macro_f1_margin']}, "
        f"shadow minimum agreement {suggested['shadow_min_agreement']}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--coin", default="bitcoin")
    parser.add_argument("--as-of", type=utc_timestamp, help="default: now")
    parser.add_argument("--models", type=int, default=DEFAULT_MODELS, help="how many models")
    parser.add_argument(
        "--ensemble", type=int, default=TrainConfig().ensemble, help="members per model"
    )
    parser.add_argument("--hours", type=int, default=DEFAULT_HOURS)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, help="write the full result here (JSON)")
    args = parser.parse_args(argv)
    if args.models < 2:
        parser.error("--models must be at least 2")
    if args.ensemble >= SEED_SPACING:
        parser.error(f"--ensemble must be below {SEED_SPACING}")

    as_of = (args.as_of or pd.Timestamp.now(tz="UTC")).floor("s")
    bars = load_raw_bars(args.raw_root, args.coin, as_of)
    seeds = [k * SEED_SPACING for k in range(1, args.models + 1)]
    config = TrainConfig(device=args.device, ensemble=args.ensemble)
    result = measure(bars, seeds, args.hours, config)
    result["as_of"] = as_of.isoformat()
    print(report(result))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
