import tempfile
from pathlib import Path

import numpy as np
import pytest
from mlflow import MlflowClient

from feature_store.tests.helpers import write_bars
from features.build import build_features
from model import tracking, validate
from model.labels import REGIMES, LabelConfig
from model.tests.test_tracking import DATA, tracking_uri, trained  # noqa: F401 (fixtures)
from model.tests.test_train import FAST, make_bars

NAME = tracking.REGISTERED_MODEL


@pytest.fixture
def registry(trained, tracking_uri):  # noqa: F811
    """Two registered versions of the same model; returns the client."""
    output_dir, result = trained
    for _ in range(2):
        tracking.log_training_run(
            output_dir, result, LabelConfig(), FAST, DATA, tracking_uri=tracking_uri, margin=-1.0
        )
    return MlflowClient(tracking_uri)


@pytest.fixture
def features():
    return build_features(make_bars())


def aliases(client):
    return client.get_registered_model(NAME).aliases


def tags(client, version):
    return client.get_model_version(NAME, version).tags


def test_first_model_skips_the_ks_test_and_goes_to_staging(registry, features):
    result = validate.validate(registry, "1", features, hours=48)

    assert result.status == "skipped" and result.promote
    assert aliases(registry) == {"staging": "1"}
    assert tags(registry, "1")["ks_test"] == "skipped"


def test_similar_candidate_passes_and_moves_staging(registry, features):
    registry.set_registered_model_alias(NAME, "production", "1")

    result = validate.validate(registry, "2", features, hours=48)

    assert result.status == "passed"
    assert [r.regime for r in result.results] == list(REGIMES)
    assert result.max_statistic == 0.0  # same model: identical predictions
    assert aliases(registry) == {"production": "1", "staging": "2"}
    version_tags = tags(registry, "2")
    assert version_tags["ks_test"] == "passed"
    assert version_tags["ks_vs_production_version"] == "1"


def bars_as_of(_as_of):
    return make_bars()


def test_beyond_the_noise_without_its_training_data_is_rejected(registry, features):
    registry.set_registered_model_alias(NAME, "production", "1")

    result = validate.validate(registry, "2", features, hours=48, threshold=0.0)

    assert result.status == "rejected" and not result.promote
    assert aliases(registry) == {"production": "1"}
    assert tags(registry, "2")["ks_test"] == "rejected"
    assert "head_to_head" in tags(registry, "2")["review_failed"]


def test_beyond_the_noise_but_as_good_is_accepted_after_review(registry, features, monkeypatch):
    registry.set_registered_model_alias(NAME, "production", "1")
    monkeypatch.setattr(validate, "MIN_REVIEW_HOURS", 10)  # the synthetic bars are short

    # The same model twice: equal on the fresh hours, so only a threshold of 0
    # sends it to review. Whether it beats persistence depends on the tiny
    # model, so compare against what the review itself measured.
    result = validate.validate(
        registry, "2", features, hours=48, threshold=0.0, training_bars=bars_as_of
    )

    review = result.review
    assert review is not None and review.hours >= validate.MIN_REVIEW_HOURS
    assert review.scores["candidate"] == pytest.approx(review.scores["production"])
    names = {c.name: c.passed for c in review.checks}
    assert names["vs_production"] and names["training_data"]
    expected = "accepted_after_review" if review.passed else "rejected"
    assert result.status == expected
    assert tags(registry, "2")["ks_test"] == expected
    assert float(tags(registry, "2")["review_candidate_macro_f1"]) == pytest.approx(
        review.scores["candidate"], abs=1e-4
    )
    if review.passed:
        assert aliases(registry) == {"production": "1", "staging": "2"}


def test_share_check():
    one_regime = np.tile([0.1, 0.1, 0.8], (100, 1))
    mixed = np.vstack([np.tile([0.8, 0.1, 0.1], (50, 1)), np.tile([0.1, 0.1, 0.8], (50, 1))])

    assert not validate.share_check(one_regime, mixed).passed
    assert validate.share_check(one_regime, one_regime).passed  # production does the same
    assert validate.share_check(mixed, one_regime).passed


def test_data_check():
    def artifact(train):
        return {"metrics": {"samples": {"train": train}}}

    assert validate.data_check(artifact(960), artifact(1000)).passed
    assert not validate.data_check(artifact(900), artifact(1000)).passed
    assert not validate.data_check({}, artifact(1000)).passed


def test_fresh_hours_start_after_productions_test_split_begins(registry):
    with tempfile.TemporaryDirectory() as tmp:
        candidate = validate.load_version(registry, "2", Path(tmp) / "c")
        production = validate.load_version(registry, "1", Path(tmp) / "p")
        everything, _, _, _ = validate.fresh_hours(candidate, production, make_bars())
        start = everything[len(everything) // 2]
        production.artifact["metrics"]["test_period"] = [str(start), str(everything[-1])]
        later, truth, _, _ = validate.fresh_hours(candidate, production, make_bars())

    assert later[0] >= start and len(later) == len(truth) < len(everything)


def test_ks_test_needs_scorable_hours(registry, features):
    registry.set_registered_model_alias(NAME, "production", "1")

    with pytest.raises(ValueError, match="No recent hours"):
        validate.validate(registry, "2", features.iloc[:5], hours=48)


def test_summary_explains_each_outcome(registry, features):
    skipped = validate.validate(registry, "1", features, hours=48)
    registry.set_registered_model_alias(NAME, "production", "1")
    rejected = validate.validate(registry, "2", features, hours=48, threshold=0.0)

    assert "skipped" in validate.summary(skipped)
    text = validate.summary(rejected)
    assert "**Rejected.**" in text and "| bullish |" in text
    assert "| head_to_head | **fail** |" in text
    assert "p-value" in text and "| p-value |" not in text


def test_main_reads_the_archive_and_exits_by_outcome(registry, tmp_path, capsys):
    write_bars(tmp_path / "raw", make_bars(), "2026-02-01T00:00Z")
    registry.set_registered_model_alias(NAME, "production", "1")
    summary_file = tmp_path / "summary.md"
    args = ["--version", "2", "--raw-root", str(tmp_path / "raw"), "--hours", "48"]

    assert validate.main([*args, "--summary", str(summary_file)]) == 0
    assert "**Passed.**" in summary_file.read_text()
    # Beyond the noise, and the review can't pass: a margin of -1 asks for a
    # macro-F1 a whole point above production's.
    assert validate.main([*args, "--threshold", "0", "--f1-margin", "-1"]) == 1


# ---- Queueing behind a candidate mid shadow test ----


@pytest.fixture
def three(registry, trained, tracking_uri):  # noqa: F811
    """Version 1 in production, 2 on staging, and a newly registered 3."""
    output_dir, result = trained
    tracking.log_training_run(
        output_dir, result, LabelConfig(), FAST, DATA, tracking_uri=tracking_uri, margin=-1.0
    )
    registry.set_registered_model_alias(NAME, "production", "1")
    registry.set_registered_model_alias(NAME, "staging", "2")
    return registry


def candidate_tags(client, **values):
    for key, value in values.items():
        client.set_model_version_tag(NAME, "2", key, value)


@pytest.mark.parametrize(
    "progress",
    [
        {},  # not checked yet
        {"staging_check": "passed"},  # shadow test running
        {"staging_check": "passed", "shadow_test": "passed"},  # promotion pending
    ],
)
def test_a_passing_version_queues_behind_an_undecided_candidate(three, features, progress):
    candidate_tags(three, **progress)

    result = validate.validate(three, "3", features, hours=48)

    assert result.promote and result.queued_behind == "2"
    assert aliases(three) == {"production": "1", "staging": "2"}
    assert tags(three, "3")["queued"] == "2"
    assert "**Queued:**" in validate.summary(result)


@pytest.mark.parametrize(
    "decided",
    [
        {"staging_check": "failed"},
        {"staging_check": "passed", "shadow_test": "failed"},
        {"staging_check": "passed", "shadow_test": "passed", "promotion": "rolled_back"},
    ],
)
def test_once_the_candidate_is_decided_the_next_version_replaces_it(three, features, decided):
    candidate_tags(three, **decided)

    result = validate.validate(three, "3", features, hours=48)

    assert result.queued_behind is None
    assert aliases(three)["staging"] == "3"
    assert "queued" not in tags(three, "3")


def test_nothing_waits_when_staging_is_production(three, features):
    three.set_registered_model_alias(NAME, "staging", "1")

    result = validate.validate(three, "3", features, hours=48)

    assert result.queued_behind is None and aliases(three)["staging"] == "3"


def test_a_rejected_version_isnt_queued(three, features):
    result = validate.validate(three, "3", features, hours=48, threshold=0.0)

    assert result.status == "rejected" and result.queued_behind is None
    assert "queued" not in tags(three, "3")
