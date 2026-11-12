"""Checks the model pipeline (cd-model.yml) runs on the hosts, inside the app's image.

Running here means each check uses the serving code, the hosts' MLflow and
Redis access, and the image's dependencies, with nothing opened to CI.

    python -m app.checks health --model-uri models:/crypto-watch-regime@staging --expect-version 7
    python -m app.checks evaluate --challenger crypto-watch-regime/7 --hours 72
    python -m app.checks decide --challenger crypto-watch-regime/7

Each prints one JSON object on stdout (logs go to stderr). ``health`` exits 1
when a check fails; ``evaluate`` reports ``waiting``, ``passed`` or ``failed``
in its output and exits 0; ``decide`` deletes the challenger's shadow records.
"""

import argparse
import json
import logging
import resource
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from app.live import LiveFeaturesError, coin_from_env, model_input, store_from_env
from app.models import LoadedModel, ModelLoadError, ModelSource
from app.shadow import ShadowRecord, ShadowStore
from feature_store.online import OnlineWindow
from model.labels import REGIMES

DEFAULT_RUNS = 50
DEFAULT_P99_MS = 200.0  # the latency SLO (docs/project_proposal.md)
DEFAULT_MAX_MEMORY_MB = 600.0  # the container's limit is 768 MB
DEFAULT_SHADOW_HOURS = 72
DEFAULT_MAX_SHARE = 0.9
# How the challenger's behaviour differs from the champion's (decision
# agreement, per-regime KS) is reported, never judged: a better model is
# supposed to differ, and live, without labelled outcomes, a difference can't be
# called better or worse. Whether a different model is good enough is decided
# offline, with labels (model.validate's review). See docs/ops/retraining.md,
# "What the shadow test judges".
#
# Accepted and ignored: cd-model passes --max-ks, and images before this one
# judged KS with it.
DEFAULT_MAX_KS = 0.7
# The class-share and KS checks need this many hours to mean anything.
DEFAULT_MIN_STAT_HOURS = 24
# A candidate may be this much more one-sided than the champion.
DEFAULT_SHARE_MARGIN = 0.1
# The champion is the control: an hour where it took this many times its own
# median, or failed, was a bad hour for the environment, and is left out.
DEFAULT_DISTURBED_FACTOR = 3.0
# The challenger may be this much slower than the champion, hour by hour...
DEFAULT_LATENCY_RATIO = 1.5
# ...unless it's so fast that the difference doesn't matter.
LATENCY_FLOOR_MS = 20.0


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


def outcome(checks: list[Check]) -> str:
    return "passed" if all(c.passed for c in checks) else "failed"


def peak_memory_mb() -> float:
    """Peak resident memory of this process (ru_maxrss is KB on Linux, bytes on macOS)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024 if sys.platform == "darwin" else 1024)


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic: the largest gap between the two ECDFs."""
    a, b = np.sort(a), np.sort(b)
    points = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, points, side="right") / len(a)
    cdf_b = np.searchsorted(b, points, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


# ---- Model health check -------------------------------------------------------


def health(
    loaded: LoadedModel,
    window: OnlineWindow | None,
    expect_version: str | None = None,
    runs: int = DEFAULT_RUNS,
    max_p99_ms: float = DEFAULT_P99_MS,
    max_memory_mb: float = DEFAULT_MAX_MEMORY_MB,
    memory: Callable[[], float] = peak_memory_mb,
) -> list[Check]:
    """Checks on a model that loaded and passed the load-time sanity check.

    Loading already proved the artifact loads and returns finite probabilities
    summing to 1 on windows around its training data (``app.models``).
    """
    predictor = loaded.predictor
    name = loaded.registry_version or loaded.source
    checks = [Check("loads", True, f"{name}, sanity check passed")]
    if expect_version is not None:
        actual = (loaded.registry_version or "").rpartition("/")[2]
        detail = f"expected {expect_version}, loaded {actual}"
        checks.append(Check("version", actual == expect_version, detail))

    if window is None:
        checks.append(Check("schema", False, "No live window in the online store to check against"))
        return checks + [Check("memory", *memory_check(memory(), max_memory_mb))]
    try:
        x = model_input(window, predictor)
    except LiveFeaturesError as err:
        checks.append(Check("schema", False, str(err)))
        return checks + [Check("memory", *memory_check(memory(), max_memory_mb))]
    checks.append(
        Check(
            "schema",
            True,
            f"{len(predictor.feature_columns)} feature columns match the online store; "
            f"window of {predictor.seq_len} hours",
        )
    )

    single = np.array([predictor.predict_proba(x)[r] for r in REGIMES])
    valid = bool(np.isfinite(single).all() and abs(single.sum() - 1) < 1e-4)
    checks.append(Check("outputs", valid, f"live window: {np.round(single, 4).tolist()}"))

    # Serving scores one window; offline evaluation scores batches. Both, and
    # repeated scoring, must agree.
    batch = predictor.predict_proba_batch(np.stack([x, x]))
    again = np.array([predictor.predict_proba(x)[r] for r in REGIMES])
    gap = float(max(np.abs(batch - single).max(), np.abs(again - single).max()))
    checks.append(Check("parity", gap < 1e-6, f"largest difference {gap:.2e}"))

    latencies = []
    for _ in range(runs):
        start = time.perf_counter()
        predictor.predict_proba(x)
        latencies.append((time.perf_counter() - start) * 1000)
    p99 = float(np.percentile(latencies, 99))
    detail = f"p99 {p99:.1f} ms over {runs} runs (limit {max_p99_ms:g})"
    checks.append(Check("latency", p99 <= max_p99_ms, detail))
    checks.append(Check("memory", *memory_check(memory(), max_memory_mb)))
    return checks


def memory_check(used_mb: float, limit_mb: float) -> tuple[bool, str]:
    return used_mb <= limit_mb, f"peak {used_mb:.0f} MB (limit {limit_mb:g})"


# ---- Shadow test evaluation ---------------------------------------------------


def shares_of(probabilities: list[dict[str, float]]) -> dict[str, float]:
    """Share of hours each regime was the most likely one."""
    predicted = [max(p, key=p.get) for p in probabilities]
    return {regime: predicted.count(regime) / len(predicted) for regime in REGIMES}


def disturbed_hours(records: list[ShadowRecord], factor: float) -> set[pd.Timestamp]:
    """Hours the environment, not the challenger, was in trouble, judged by the champion.

    Both models are scored in the same process, on the same input, moments
    apart, so a saturated CPU, swapping or an unreachable dependency hits both.
    The champion is a known model: an hour where it failed, or took more than
    ``factor`` times its own median, was a bad hour for the host, whatever the
    cause, and says nothing about the challenger. Nobody needs to announce it.
    Without a champion (the first production model) there's no control.
    """
    timed = [
        r.champion.latency_ms
        for r in records
        if r.champion.registry_version is not None and r.champion.latency_ms is not None
    ]
    if not timed:
        return set()
    limit = factor * float(np.median(timed))
    return {
        r.bar_time
        for r in records
        if r.champion.registry_version is not None
        and (r.champion.error is not None or (r.champion.latency_ms or 0.0) > limit)
    }


def current_champion(records: list[ShadowRecord]) -> str | None:
    """The champion version in the newest record that has one."""
    versioned = [r for r in records if r.champion.registry_version is not None]
    return max(versioned, key=lambda r: r.bar_time).champion.registry_version if versioned else None


def evaluate(
    records: list[ShadowRecord],
    hours: int = DEFAULT_SHADOW_HOURS,
    max_p99_ms: float = DEFAULT_P99_MS,
    max_share: float = DEFAULT_MAX_SHARE,
    max_ks: float = DEFAULT_MAX_KS,
    min_stat_hours: int = DEFAULT_MIN_STAT_HOURS,
    share_margin: float = DEFAULT_SHARE_MARGIN,
    disturbed_factor: float = DEFAULT_DISTURBED_FACTOR,
    latency_ratio: float = DEFAULT_LATENCY_RATIO,
    champion: str | None = None,
) -> dict:
    """Judge a challenger's shadow records once there's enough data to decide.

    The champion is the control group. Hours where it shows the environment was
    in trouble are left out (``disturbed_hours``), and the challenger's latency
    is judged against the champion's in the same hour, so an incident on the
    host, announced or not, can't decide the test.

    Enough data means ``hours`` usable hours and at least ``min_stat_hours``:
    the class-share check means nothing on fewer. Until then the result is
    ``waiting``: nothing is decided, and the shadow test keeps recording.

    Judged: errors, latency and class share, the things live conditions can
    show that offline checks can't. Reported only: how often the challenger
    picks the champion's regime, and the per-regime KS statistic between their
    probabilities. ``max_ks`` is accepted for older callers and ignored.

    Every hour must be judged against the same control: the version production
    serves now. Hours scored against an earlier champion (production moved
    during the window) are left out like disturbed ones. The current champion
    is ``champion`` if given, otherwise the one in the newest record.
    """
    needed = max(hours, min_stat_hours)
    disturbed = disturbed_hours(records, disturbed_factor)
    records = [r for r in records if r.bar_time not in disturbed]
    current = champion or current_champion(records)
    superseded = [
        r
        for r in records
        if current is not None
        and r.champion.registry_version is not None
        and r.champion.registry_version != current
    ]
    records = [r for r in records if r not in superseded]
    result: dict = {
        "records": len(records),
        "hours": needed,
        "left_out": len(disturbed),
        "superseded": len(superseded),
    }
    if len(records) < needed:
        return {**result, "status": "waiting", "checks": []}
    result["first_hour"] = records[0].bar_time.isoformat()
    result["last_hour"] = records[-1].bar_time.isoformat()
    champions = sorted({r.champion.registry_version or "" for r in records} - {""})
    result["champion"] = ", ".join(champions) or None

    errors = [r for r in records if r.challenger.error is not None]
    checks = [
        Check(
            "errors",
            not errors,
            f"{len(errors)} of {len(records)} hours failed"
            + (f", e.g. {errors[0].challenger.error}" if errors else ""),
        )
    ]
    scored = [r for r in records if r.challenger.error is None]
    if not scored:
        return {**result, "status": "failed", "checks": [asdict(c) for c in checks]}

    # One scoring per hour can't estimate a p99. What it can catch is a model
    # that's slow all the time: the median, compared hour by hour with the
    # champion's (same host, same moment), with the SLO as a backstop. The p99
    # of real requests is the chaos suite's load and the HighLatencyP99 alert.
    latencies = [r.challenger.latency_ms for r in scored]
    median, slowest = float(np.median(latencies)), float(np.max(latencies))
    ratios = [
        r.challenger.latency_ms / r.champion.latency_ms for r in scored if r.champion.latency_ms
    ]
    champion_times = [r.champion.latency_ms for r in scored if r.champion.latency_ms]
    champion_median = float(np.median(champion_times)) if champion_times else None
    detail = f"median {median:.1f} ms (SLO {max_p99_ms:g}), slowest {slowest:.1f} ms"
    # Over the SLO counts against the challenger only where the champion
    # wasn't: if both were, the host was slow, not the model.
    passed = median <= max_p99_ms or (champion_median is not None and champion_median > max_p99_ms)
    if ratios:
        ratio = float(np.median(ratios))
        result["latency_ratio"] = round(ratio, 3)
        detail += f"; {ratio:.2f}x the champion in the same hour (limit {latency_ratio:g}x"
        detail += f", ignored under {LATENCY_FLOOR_MS:g} ms)"
        passed = passed and (ratio <= latency_ratio or median <= LATENCY_FLOOR_MS)
    checks.append(Check("latency", passed, f"{detail} over {len(latencies)} hours"))
    result["median_ms"] = round(median, 3)
    result["slowest_ms"] = round(slowest, 3)

    if len(scored) < min_stat_hours:  # only when hours failed, which already fails the test
        skipped = f"skipped: only {len(scored)} hours scored (needs {min_stat_hours})"
        checks.append(Check("class_share", True, skipped))
        return {**result, "status": outcome(checks), "checks": [asdict(c) for c in checks]}

    paired = [r for r in scored if r.champion.probabilities is not None]
    shares = shares_of([r.challenger.probabilities for r in scored])
    top = max(shares, key=shares.get)
    detail = f"{top} predicted for {shares[top]:.0%} of hours"
    if paired:
        # A candidate as one-sided as the model already serving isn't a regression.
        champion_share = shares_of([r.champion.probabilities for r in paired])[top]
        passed = shares[top] <= max_share or shares[top] <= champion_share + share_margin
        detail += (
            f" (limit {max_share:.0%}, or the champion's {champion_share:.0%}"
            f" plus {share_margin:.0%})"
        )
    else:
        passed = shares[top] <= max_share
        detail += f" (limit {max_share:.0%})"
    checks.append(Check("class_share", passed, detail))
    result["max_share"] = round(shares[top], 4)

    if not paired:
        return {**result, "status": outcome(checks), "checks": [asdict(c) for c in checks]}

    # Reported, not judged (see DEFAULT_MAX_KS): a better model is supposed to
    # differ, and the probability shape also differs between model types (an
    # ensemble's averages are smoother than one model's) even when every
    # decision is the same.

    def top_regime(probabilities: dict[str, float]) -> str:
        return max(probabilities, key=probabilities.get)

    agreed = sum(
        top_regime(r.challenger.probabilities) == top_regime(r.champion.probabilities)
        for r in paired
    )
    agreement = agreed / len(paired)
    result["agreement"] = round(agreement, 4)
    detail = f"for information: same regime as the champion in {agreed} of {len(paired)} hours"
    checks.append(Check("agreement", True, f"{detail} ({agreement:.0%})"))
    statistics = {
        regime: ks_statistic(
            np.array([r.challenger.probabilities[regime] for r in paired]),
            np.array([r.champion.probabilities[regime] for r in paired]),
        )
        for regime in REGIMES
    }
    worst = max(statistics, key=statistics.get)
    detail = ", ".join(f"{r} {s:.3f}" for r, s in statistics.items())
    checks.append(Check("ks", True, f"for information: {detail} over {len(paired)} paired hours"))
    result["max_ks"] = round(statistics[worst], 4)
    return {**result, "status": outcome(checks), "checks": [asdict(c) for c in checks]}


# ---- Command line -------------------------------------------------------------


def _shadow_store() -> ShadowStore:
    store = store_from_env()
    if store is None:
        raise SystemExit("REDIS_URL is not set")
    return ShadowStore(store.client)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    health_cmd = commands.add_parser("health", help="model health check")
    health_cmd.add_argument("--model-uri", required=True)
    health_cmd.add_argument("--expect-version", help="fail unless the alias resolves to it")
    health_cmd.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    health_cmd.add_argument("--max-p99-ms", type=float, default=DEFAULT_P99_MS)
    health_cmd.add_argument("--max-memory-mb", type=float, default=DEFAULT_MAX_MEMORY_MB)

    evaluate_cmd = commands.add_parser("evaluate", help="judge a challenger's shadow records")
    evaluate_cmd.add_argument("--challenger", required=True, help="e.g. crypto-watch-regime/7")
    evaluate_cmd.add_argument("--hours", type=int, default=DEFAULT_SHADOW_HOURS)
    evaluate_cmd.add_argument("--max-p99-ms", type=float, default=DEFAULT_P99_MS)
    evaluate_cmd.add_argument("--max-share", type=float, default=DEFAULT_MAX_SHARE)
    evaluate_cmd.add_argument(
        "--max-ks", type=float, default=DEFAULT_MAX_KS, help="ignored: KS is only reported"
    )
    evaluate_cmd.add_argument("--min-stat-hours", type=int, default=DEFAULT_MIN_STAT_HOURS)
    evaluate_cmd.add_argument("--share-margin", type=float, default=DEFAULT_SHARE_MARGIN)
    evaluate_cmd.add_argument("--disturbed-factor", type=float, default=DEFAULT_DISTURBED_FACTOR)
    evaluate_cmd.add_argument("--latency-ratio", type=float, default=DEFAULT_LATENCY_RATIO)
    evaluate_cmd.add_argument(
        "--champion", help="production's version (default: the champion in the newest record)"
    )

    decide_cmd = commands.add_parser("decide", help="delete a decided challenger's records")
    decide_cmd.add_argument("--challenger", required=True)

    args = parser.parse_args(argv)
    coin = coin_from_env()

    if args.command == "health":
        try:
            loaded = ModelSource(uri=args.model_uri).load()
        except ModelLoadError as err:
            failed = [asdict(Check("loads", False, str(err)))]
            print(json.dumps({"status": "failed", "checks": failed}))
            return 1
        store = store_from_env()
        window = store.read(coin) if store is not None else None
        checks = health(
            loaded, window, args.expect_version, args.runs, args.max_p99_ms, args.max_memory_mb
        )
        status = outcome(checks)
        print(
            json.dumps(
                {
                    "status": status,
                    "model": loaded.registry_version,
                    "checks": [asdict(c) for c in checks],
                }
            )
        )
        return 0 if status == "passed" else 1

    store = _shadow_store()
    if args.command == "evaluate":
        records = store.read(coin, args.challenger)
        result = evaluate(
            records,
            args.hours,
            args.max_p99_ms,
            args.max_share,
            args.max_ks,
            args.min_stat_hours,
            args.share_margin,
            args.disturbed_factor,
            args.latency_ratio,
            args.champion,
        )
        print(json.dumps({"challenger": args.challenger, **result}))
        return 0

    store.decide(coin, args.challenger)
    print(json.dumps({"challenger": args.challenger, "status": "decided"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
