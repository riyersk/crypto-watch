import json

import pandas as pd
import pytest

from model import cd
from model.tests.test_tracking import tracking_uri, trained  # noqa: F401 (fixtures)
from model.tests.test_validate import NAME, registry, tags  # noqa: F401 (fixtures)

CHECKED = pd.Timestamp("2026-11-09T12:00Z")


@pytest.fixture
def candidate(registry):  # noqa: F811
    """Version 2 on staging, version 1 in production."""
    registry.set_registered_model_alias(NAME, "staging", "2")
    registry.set_registered_model_alias(NAME, "production", "1")
    return registry


def tag(client, **values):
    for key, value in values.items():
        client.set_model_version_tag(NAME, "2", key, value)


def test_nothing_to_do_without_a_staging_version(registry):  # noqa: F811
    assert cd.plan(registry).action == "none"


def test_nothing_to_do_when_staging_is_already_production(registry):  # noqa: F811
    registry.set_registered_model_alias(NAME, "staging", "1")
    registry.set_registered_model_alias(NAME, "production", "1")

    assert cd.plan(registry).action == "none"


def test_a_candidate_without_its_staging_check_waits(candidate):
    result = cd.plan(candidate)

    assert result.action == "none"
    assert "check-staging" in result.reason


def test_a_candidate_that_failed_its_check_is_never_evaluated(candidate):
    tag(candidate, staging_check="failed", staging_check_at=CHECKED.isoformat())

    assert cd.plan(candidate, at=CHECKED + pd.Timedelta(days=30)).action == "none"


def test_the_shadow_window_is_evaluated_once_its_hours_have_passed(candidate):
    tag(candidate, staging_check="passed", staging_check_at=CHECKED.isoformat())

    early = cd.plan(candidate, hours=72, at=CHECKED + pd.Timedelta(hours=70))
    due = cd.plan(candidate, hours=72, at=CHECKED + pd.Timedelta(hours=72))

    assert early.action == "none"
    assert "about 2 hours left" in early.reason
    assert (due.action, due.version, due.production) == ("evaluate", "2", "1")


def test_a_candidate_accepted_after_review_skips_the_shadow_ks_check(candidate):
    tag(candidate, staging_check="passed", staging_check_at=CHECKED.isoformat())
    due = CHECKED + pd.Timedelta(hours=72)

    assert cd.plan(candidate, hours=72, at=due).skip_ks is False
    tag(candidate, ks_test="accepted_after_review")
    accepted = cd.plan(candidate, hours=72, at=due)

    assert (accepted.action, accepted.skip_ks) == ("evaluate", True)
    assert "accepted offline" in accepted.reason
    assert "skip_ks=true" in accepted.outputs()


def test_a_short_window_waits_for_the_hours_the_statistics_need(candidate):
    tag(candidate, staging_check="passed", staging_check_at=CHECKED.isoformat())

    early = cd.plan(candidate, hours=3, at=CHECKED + pd.Timedelta(hours=5), min_stat_hours=24)
    due = cd.plan(candidate, hours=3, at=CHECKED + pd.Timedelta(hours=24), min_stat_hours=24)

    assert early.action == "none"
    assert "24-hour window" in early.reason
    assert due.action == "evaluate"


def test_a_passed_shadow_test_is_promoted_once(candidate):
    tag(candidate, staging_check="passed", staging_check_at=CHECKED.isoformat())
    tag(candidate, shadow_test="passed")
    assert cd.plan(candidate).action == "promote"

    tag(candidate, promotion="rolled_back")
    assert cd.plan(candidate).action == "none"


def test_a_failed_shadow_test_is_never_promoted(candidate):
    tag(candidate, staging_check="passed", staging_check_at=CHECKED.isoformat())
    tag(candidate, shadow_test="failed")

    assert cd.plan(candidate).action == "none"


def test_record_check_tags_the_result_and_the_failures(candidate):
    result = {
        "status": "failed",
        "checks": [
            {"name": "loads", "passed": True, "detail": "ok"},
            {"name": "latency", "passed": False, "detail": "p99 | 300 ms"},
        ],
    }

    summary = cd.record_check(candidate, "2", result)

    assert tags(candidate, "2")["staging_check"] == "failed"
    assert tags(candidate, "2")["staging_check_failed"] == "latency"
    assert "staging_check_at" in tags(candidate, "2")
    assert "| latency | **fail** | p99 / 300 ms |" in summary


def test_a_waiting_shadow_test_records_nothing(candidate):
    summary = cd.record_shadow(candidate, "2", {"status": "waiting", "records": 5, "hours": 72})

    assert "shadow_test" not in tags(candidate, "2")
    assert "5 of 72 usable hours" in summary


def test_the_summary_says_how_many_hours_were_left_out(candidate):
    waiting = {"status": "waiting", "records": 20, "hours": 24, "left_out": 3}

    summary = cd.record_shadow(candidate, "2", waiting)

    assert "20 of 24 usable hours so far. 3 more left out: the champion showed" in summary


def test_a_decided_shadow_test_is_tagged(candidate):
    result = {
        "status": "passed",
        "records": 72,
        "champion": "crypto-watch-regime/1",
        "median_ms": 3.2,
        "max_share": 0.5,
        "agreement": 0.96,
        "max_ks": 0.1,
        "checks": [],
    }

    cd.record_shadow(candidate, "2", result)

    recorded = tags(candidate, "2")
    assert recorded["shadow_test"] == "passed"
    assert recorded["shadow_hours"] == "72"
    assert recorded["shadow_max_ks"] == "0.1"
    assert recorded["shadow_agreement"] == "0.96"
    assert recorded["shadow_vs_production_version"] == "crypto-watch-regime/1"


@pytest.mark.parametrize("outcome", ["promoted", "rolled_back", "rollback_failed"])
def test_record_promotion(candidate, outcome):
    summary = cd.record_promotion(candidate, "2", "1", outcome)

    assert tags(candidate, "2")["promotion"] == outcome
    assert outcome.replace("_", " ") in summary


def test_a_check_that_didnt_run_counts_as_failed(tmp_path):
    empty = tmp_path / "empty.json"
    empty.write_text("")

    assert cd.load_result(empty)["status"] == "failed"
    assert cd.load_result(tmp_path / "missing.json")["status"] == "failed"


def test_a_new_staging_version_needs_its_check(candidate):
    needed, version, _ = cd.needs_check(candidate)

    assert (needed, version) == (True, "2")


def test_a_checked_candidate_isnt_checked_again(candidate):
    tag(candidate, staging_check="passed", staging_check_at=CHECKED.isoformat())

    needed, version, reason = cd.needs_check(candidate)

    assert (needed, version) == (False, "2")
    assert "isn't checked again" in reason
    assert tags(candidate, "2")["staging_check_at"] == CHECKED.isoformat()  # window untouched


def test_nothing_to_check_without_a_candidate(registry):  # noqa: F811
    assert cd.needs_check(registry)[0] is False
    registry.set_registered_model_alias(NAME, "staging", "1")
    registry.set_registered_model_alias(NAME, "production", "1")
    assert cd.needs_check(registry)[0] is False


def test_withdrawing_points_staging_back_at_production(candidate):
    summary = cd.withdraw(candidate, "2", at="2026-11-10T04:00:00+00:00")

    assert candidate.get_registered_model(NAME).aliases == {"staging": "1", "production": "1"}
    assert tags(candidate, "2")["withdrawn"] == "2026-11-10T04:00:00+00:00"
    assert "next version that passes validation" in summary
    assert cd.plan(candidate).action == "none"  # staging is production


@pytest.mark.parametrize(
    ("staging", "message"), [("1", "in production"), (None, "staging is version None")]
)
def test_withdrawing_only_takes_the_candidate_on_staging(candidate, staging, message):
    if staging is None:
        candidate.delete_registered_model_alias(NAME, "staging")
    else:
        candidate.set_registered_model_alias(NAME, "staging", staging)

    with pytest.raises(ValueError, match=message):
        cd.withdraw(candidate, staging or "2")
    assert "withdrawn" not in tags(candidate, "2")


def test_withdrawing_a_version_not_on_staging_changes_nothing(candidate):
    with pytest.raises(ValueError, match="not 1"):
        cd.withdraw(candidate, "1")
    assert candidate.get_registered_model(NAME).aliases["staging"] == "2"


def test_main_needs_the_mlflow_address(monkeypatch, capsys):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    assert cd.main(["next"]) == 2
    assert "Set MLFLOW_TRACKING_URI" in capsys.readouterr().err


def test_main_writes_the_plan_and_the_status(candidate, tracking_uri, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    output, summary = tmp_path / "output", tmp_path / "summary.md"
    result = tmp_path / "health.json"
    result.write_text(json.dumps({"status": "passed", "checks": []}))

    assert cd.main(["--summary", str(summary), "next", "--output", str(output)]) == 0
    assert "action=none" in output.read_text()
    assert cd.main(["--summary", str(summary), "needs-check", "--output", str(output)]) == 0
    assert "needed=true\nversion=2\n" in output.read_text()

    args = ["record-check", "--version", "2", "--result", str(result)]
    assert cd.main(["--summary", str(summary), *args, "--status-output", str(output)]) == 0
    assert output.read_text().endswith("status=passed\n")
    assert "Staging check: version 2 passed" in summary.read_text()


def test_reset_forgets_only_the_pipelines_tags(candidate):
    tag(
        candidate,
        staging_check="passed",
        staging_check_at=CHECKED.isoformat(),
        shadow_test="failed",
        shadow_max_ks="1.0",
        promotion="rolled_back",
        withdrawn="2026-11-10T04:00:00+00:00",
        ks_test="passed",
    )

    removed = cd.reset(candidate, "2")

    assert removed == sorted(
        [
            "promotion",
            "shadow_max_ks",
            "shadow_test",
            "staging_check",
            "staging_check_at",
            "withdrawn",
        ]
    )
    remaining = tags(candidate, "2")
    assert remaining["ks_test"] == "passed"
    assert not any(k.startswith(cd.PIPELINE_TAGS) for k in remaining)
    assert cd.plan(candidate).reason.endswith("(run cd-model: check-staging).")
