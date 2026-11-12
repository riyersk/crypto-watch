import json

import fakeredis
import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp

from app import checks
from app.models import LoadedModel
from app.predictor import Predictor
from app.shadow import ModelScore, ShadowRecord, ShadowStore
from app.tests.conftest import make_artifact
from app.tests.test_live import BAR, NOW, window
from feature_store.online import RedisOnlineStore
from model.labels import REGIMES

CHALLENGER = "crypto-watch-regime/7"


@pytest.fixture
def loaded(model_artifact) -> LoadedModel:
    return LoadedModel(Predictor.load(model_artifact), CHALLENGER, "models:/x@staging", NOW)


def by_name(results) -> dict[str, checks.Check]:
    return {c.name: c for c in results}


# ---- KS statistic ----


@pytest.mark.parametrize("seed", range(5))
def test_ks_statistic_matches_scipy(seed):
    rng = np.random.default_rng(seed)
    a, b = rng.random(72), rng.random(60) ** 2

    assert checks.ks_statistic(a, b) == pytest.approx(ks_2samp(a, b).statistic)


def test_peak_memory_is_in_megabytes():
    assert 10 < checks.peak_memory_mb() < 100_000


def test_ks_statistic_of_identical_samples_is_zero():
    a = np.array([0.1, 0.2, 0.2, 0.9])
    assert checks.ks_statistic(a, a) == 0


# ---- Health check ----


def test_a_healthy_model_passes_every_check(loaded):
    results = checks.health(loaded, window(), expect_version="7", memory=lambda: 300)

    assert checks.outcome(results) == "passed"
    assert set(by_name(results)) == {
        "loads",
        "version",
        "schema",
        "outputs",
        "parity",
        "latency",
        "memory",
    }


def test_the_wrong_version_fails(loaded):
    results = by_name(checks.health(loaded, window(), expect_version="8", memory=lambda: 300))

    assert not results["version"].passed
    assert "expected 8, loaded 7" in results["version"].detail


def test_features_the_model_doesnt_expect_fail_the_schema_check(loaded):
    other = window(columns=tuple(f"x{i}" for i in range(7)))

    results = checks.health(loaded, other, memory=lambda: 300)

    assert checks.outcome(results) == "failed"
    assert not by_name(results)["schema"].passed


def test_no_live_window_fails_the_schema_check(loaded):
    results = by_name(checks.health(loaded, None, memory=lambda: 300))

    assert not results["schema"].passed
    assert "memory" in results


def test_latency_and_memory_limits(loaded):
    results = by_name(
        checks.health(loaded, window(), runs=5, max_p99_ms=0, max_memory_mb=100, memory=lambda: 300)
    )

    assert not results["latency"].passed
    assert not results["memory"].passed
    assert "peak 300 MB (limit 100)" in results["memory"].detail


# ---- Shadow test evaluation ----


def probs(top: str, p: float = 0.8) -> dict[str, float]:
    rest = (1 - p) / (len(REGIMES) - 1)
    return {r: (p if r == top else rest) for r in REGIMES}


def records(
    n: int,
    tops=None,
    champion_tops=None,
    latency: float = 2.0,
    errors: int = 0,
    champion: bool = True,
) -> list[ShadowRecord]:
    rng = np.random.default_rng(0)
    tops = tops or [REGIMES[i % len(REGIMES)] for i in range(n)]
    champion_tops = champion_tops or tops
    out = []
    for i in range(n):
        bar = BAR + pd.Timedelta(hours=i)
        p = 0.6 + 0.3 * rng.random()
        if i < errors:
            challenger = ModelScore(CHALLENGER, "sha256:c", error="boom")
        else:
            challenger = ModelScore(CHALLENGER, "sha256:c", probs(tops[i], p), latency)
        champ = (
            ModelScore("crypto-watch-regime/3", "sha256:p", probs(champion_tops[i], p), 2.0)
            if champion
            else ModelScore(None, None, error="No model loaded")
        )
        out.append(ShadowRecord(bar, bar + pd.Timedelta("1min"), challenger, champ))
    return out


def test_waits_until_the_window_is_complete():
    result = checks.evaluate(records(10), hours=12)

    assert result["status"] == "waiting"
    assert result["records"] == 10


def test_a_candidate_like_the_champion_passes():
    result = checks.evaluate(records(12), hours=12, min_stat_hours=12)

    assert result["status"] == "passed"
    assert result["champion"] == "crypto-watch-regime/3"
    assert result["max_ks"] == 0
    assert result["agreement"] == 1.0
    assert result["first_hour"] == BAR.isoformat()
    names = {c["name"] for c in result["checks"]}
    assert names == {"errors", "latency", "class_share", "agreement", "ks"}


@pytest.mark.parametrize(
    ("kwargs", "failing"),
    [
        ({"errors": 1}, "errors"),
        ({"latency": 500.0}, "latency"),
        ({"tops": ["flat"] * 12, "champion": False}, "class_share"),
    ],
)
def test_each_check_can_block(kwargs, failing):
    result = checks.evaluate(records(12, **kwargs), hours=12, min_stat_hours=12)

    assert result["status"] == "failed"
    assert [c["name"] for c in result["checks"] if not c["passed"]] == [failing]


def test_without_a_champion_behaviour_isnt_reported():
    result = checks.evaluate(records(12, champion=False), hours=12, min_stat_hours=12)

    assert result["status"] == "passed"
    assert "agreement" not in result and "max_ks" not in result


def test_same_decisions_pass_however_different_the_probabilities():
    # Version 10 vs 3: an ensemble's smoother probabilities, the same regime every hour.
    rng = np.random.default_rng(1)
    shaped = []
    for record in records(25, tops=["flat"] * 25):
        sharp = probs("flat", 0.95)
        smooth = {"bearish": 0.2 + 0.1 * rng.random(), "flat": 0.5, "bullish": 0.2}
        shaped.append(
            ShadowRecord(
                record.bar_time,
                record.recorded_at,
                ModelScore(CHALLENGER, "sha256:c", smooth, 2.0),
                ModelScore("crypto-watch-regime/3", "sha256:p", sharp, 2.0),
            )
        )

    result = checks.evaluate(shaped, hours=25, min_stat_hours=24)

    assert result["status"] == "passed"
    assert result["agreement"] == 1.0
    assert result["max_ks"] > 0.7  # would have failed the old KS check


def test_a_different_challenger_isnt_blocked_for_being_different():
    # Agrees with the champion in 4 of 12 hours: reported, not judged.
    disagreeing = records(12, champion_tops=["flat"] * 12)

    result = checks.evaluate(disagreeing, hours=12, min_stat_hours=12, max_ks=0.0)

    behaviour = {c["name"]: c for c in result["checks"]}
    assert result["status"] == "passed"
    assert result["agreement"] == pytest.approx(4 / 12, abs=1e-4)
    assert behaviour["agreement"]["detail"].startswith("for information")
    assert behaviour["ks"]["detail"].startswith("for information")


def test_one_slow_hour_doesnt_fail_latency_but_a_slow_model_does():
    # The real case: 4 hours, one scored while staging's CPUs were saturated.
    one_slow = records(4)
    one_slow[2] = ShadowRecord(
        one_slow[2].bar_time,
        one_slow[2].recorded_at,
        ModelScore(CHALLENGER, "sha256:c", one_slow[2].challenger.probabilities, 238.4),
        one_slow[2].champion,
    )

    passed = {c["name"]: c for c in checks.evaluate(one_slow, hours=4, min_stat_hours=4)["checks"]}
    slow = checks.evaluate(records(4, latency=250.0), hours=4, min_stat_hours=4)
    failed = {c["name"]: c for c in slow["checks"]}

    assert passed["latency"]["passed"]
    assert "slowest 238.4 ms" in passed["latency"]["detail"]
    assert not failed["latency"]["passed"]


def test_a_short_window_waits_for_enough_data_instead_of_deciding():
    # The real case: 4 hours, the candidate said "flat" every time, and its
    # probabilities sat just above the champion's, so KS was 1.0 on every regime.
    short = records(4, tops=["flat"] * 4, champion_tops=["bearish"] * 4)

    result = checks.evaluate(short, hours=4)

    assert result["status"] == "waiting"
    assert result["hours"] == checks.DEFAULT_MIN_STAT_HOURS
    assert result["checks"] == []


def test_a_candidate_as_one_sided_as_the_champion_passes_class_share():
    mostly_flat = ["flat"] * 22 + ["bearish"] * 2
    result = checks.evaluate(records(24, tops=["flat"] * 24, champion_tops=mostly_flat), hours=24)

    by_name = {c["name"]: c for c in result["checks"]}
    assert by_name["class_share"]["passed"]
    assert "the champion's 92%" in by_name["class_share"]["detail"]


def test_a_candidate_much_more_one_sided_than_the_champion_fails_class_share():
    balanced = ["flat"] * 12 + ["bearish"] * 6 + ["bullish"] * 6
    result = checks.evaluate(records(24, tops=["flat"] * 24, champion_tops=balanced), hours=24)

    by_name = {c["name"]: c for c in result["checks"]}
    assert not by_name["class_share"]["passed"]
    assert result["status"] == "failed"


def test_every_hour_failing_is_a_failure():
    result = checks.evaluate(records(4, errors=4), hours=4, min_stat_hours=4)

    assert result["status"] == "failed"


# ---- Command line ----


@pytest.fixture
def redis_store(monkeypatch):
    store = RedisOnlineStore(fakeredis.FakeRedis())
    monkeypatch.setattr(checks, "store_from_env", lambda: store)
    return store


def test_cli_evaluates_then_decides(redis_store, capsys):
    shadow = ShadowStore(redis_store.client)
    for record in records(3):
        shadow.add("bitcoin", record)

    args = ["evaluate", "--challenger", CHALLENGER, "--hours", "3", "--min-stat-hours", "3"]
    assert checks.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["challenger"] == CHALLENGER
    assert result["status"] == "passed"

    assert checks.main(["decide", "--challenger", CHALLENGER]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "decided"
    assert shadow.read("bitcoin", CHALLENGER) == []
    assert shadow.is_decided("bitcoin", CHALLENGER)


def test_cli_health_prints_json_and_exits_on_the_result(
    redis_store, loaded, monkeypatch, capsys, tmp_path
):
    redis_store.write(window())

    class Source:
        def __init__(self, uri):
            self.uri = uri

        def load(self):
            return loaded

    monkeypatch.setattr(checks, "ModelSource", Source)
    # The memory limit is checked in test_latency_and_memory_limits; here the test
    # process's own memory (pytest, torch) shouldn't decide the result.
    args = ["health", "--model-uri", "models:/crypto-watch-regime@staging", "--runs", "3"]
    args += ["--max-memory-mb", "100000"]

    assert checks.main([*args, "--expect-version", "7"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "passed"
    assert checks.main([*args, "--expect-version", "8"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "failed"


def test_cli_health_reports_a_model_that_wont_load(redis_store, monkeypatch, capsys, tmp_path):
    path = make_artifact(tmp_path / "bad", nan_weights=True)

    class Source:
        def __init__(self, uri):
            pass

        def load(self):
            from app.models import ModelSource

            return ModelSource(path=path).load()

    monkeypatch.setattr(checks, "ModelSource", Source)

    assert checks.main(["health", "--model-uri", "models:/crypto-watch-regime@staging"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "failed"
    assert result["checks"][0]["name"] == "loads"


def timed(record: ShadowRecord, challenger_ms: float, champion_ms: float, **errors) -> ShadowRecord:
    """The same hour with other latencies (and errors: challenger=..., champion=...)."""
    challenger = ModelScore(
        CHALLENGER,
        "sha256:c",
        None if "challenger" in errors else record.challenger.probabilities,
        None if "challenger" in errors else challenger_ms,
        errors.get("challenger"),
    )
    champion = ModelScore(
        "crypto-watch-regime/3",
        "sha256:p",
        None if "champion" in errors else record.champion.probabilities,
        None if "champion" in errors else champion_ms,
        errors.get("champion"),
    )
    return ShadowRecord(record.bar_time, record.recorded_at, challenger, champion)


def test_hours_the_champion_shows_were_bad_for_the_host_are_left_out():
    # Nobody announced it: three hours where both models crawled (a saturated CPU).
    hours = records(27)
    for i in (3, 4, 5):
        hours[i] = timed(hours[i], challenger_ms=900.0, champion_ms=850.0)

    not_yet = checks.evaluate(hours[:26], hours=24)
    decided = checks.evaluate(hours, hours=24)

    assert (not_yet["status"], not_yet["records"], not_yet["left_out"]) == ("waiting", 23, 3)
    assert (decided["status"], decided["records"], decided["left_out"]) == ("passed", 24, 3)
    assert decided["slowest_ms"] < 900


def test_an_hour_where_both_models_failed_is_the_environments_fault():
    hours = records(25)
    hours[7] = timed(hours[7], 0, 0, challenger="Redis timeout", champion="Redis timeout")

    result = checks.evaluate(hours, hours=24)

    assert result["status"] == "passed"
    assert result["left_out"] == 1


def test_an_hour_where_only_the_challenger_failed_counts_against_it():
    hours = records(24)
    hours[7] = timed(hours[7], 0, 2.0, challenger="shape mismatch")

    result = checks.evaluate(hours, hours=24)

    assert result["status"] == "failed"
    assert [c["name"] for c in result["checks"] if not c["passed"]] == ["errors"]


def test_a_challenger_slower_than_the_champion_every_hour_fails_latency():
    hours = [timed(r, challenger_ms=60.0, champion_ms=30.0) for r in records(24)]

    result = checks.evaluate(hours, hours=24)

    latency = {c["name"]: c for c in result["checks"]}["latency"]
    assert not latency["passed"]
    assert "2.00x the champion" in latency["detail"]


def test_a_difference_too_small_to_matter_passes():
    hours = [timed(r, challenger_ms=4.0, champion_ms=2.0) for r in records(24)]

    assert {c["name"]: c for c in checks.evaluate(hours, hours=24)["checks"]}["latency"]["passed"]


def test_a_host_slow_all_window_doesnt_fail_a_challenger_as_fast_as_the_champion():
    hours = [timed(r, challenger_ms=300.0, champion_ms=290.0) for r in records(24)]

    result = checks.evaluate(hours, hours=24)

    assert {c["name"]: c for c in result["checks"]}["latency"]["passed"]


def test_over_the_slo_where_the_champion_isnt_fails():
    hours = [timed(r, challenger_ms=250.0, champion_ms=190.0) for r in records(24)]

    result = checks.evaluate(hours, hours=24, latency_ratio=2.0)

    assert not {c["name"]: c for c in result["checks"]}["latency"]["passed"]


def with_champion(record: ShadowRecord, version: str) -> ShadowRecord:
    champion = record.champion
    return ShadowRecord(
        record.bar_time,
        record.recorded_at,
        record.challenger,
        ModelScore(version, champion.model_version, champion.probabilities, champion.latency_ms),
    )


def test_hours_against_an_earlier_champion_are_left_out():
    # Production moved from version 3 to 10 six hours into the window.
    hours = [
        with_champion(r, "crypto-watch-regime/3" if i < 6 else "crypto-watch-regime/10")
        for i, r in enumerate(records(18))
    ]

    short = checks.evaluate(hours, hours=18, min_stat_hours=12)
    enough = checks.evaluate(hours, hours=12, min_stat_hours=12)

    assert (short["status"], short["records"], short["superseded"]) == ("waiting", 12, 6)
    assert (enough["status"], enough["champion"]) == ("passed", "crypto-watch-regime/10")


def test_the_current_champion_can_be_given():
    hours = [
        with_champion(r, "crypto-watch-regime/3" if i < 6 else "crypto-watch-regime/10")
        for i, r in enumerate(records(18))
    ]

    result = checks.evaluate(hours, hours=6, min_stat_hours=6, champion="crypto-watch-regime/3")

    assert (result["records"], result["superseded"]) == (6, 12)


def test_without_a_champion_nothing_is_superseded():
    result = checks.evaluate(records(12, champion=False), hours=12, min_stat_hours=12)

    assert result["superseded"] == 0
