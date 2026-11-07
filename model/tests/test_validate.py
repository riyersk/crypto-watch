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


def test_failed_ks_test_leaves_aliases_alone(registry, features):
    registry.set_registered_model_alias(NAME, "production", "1")

    result = validate.validate(registry, "2", features, hours=48, threshold=0.0)

    assert result.status == "failed" and not result.promote
    assert aliases(registry) == {"production": "1"}
    assert tags(registry, "2")["ks_test"] == "failed"


def test_ks_test_needs_scorable_hours(registry, features):
    registry.set_registered_model_alias(NAME, "production", "1")

    with pytest.raises(ValueError, match="No recent hours"):
        validate.validate(registry, "2", features.iloc[:5], hours=48)


def test_summary_explains_each_outcome(registry, features):
    skipped = validate.validate(registry, "1", features, hours=48)
    registry.set_registered_model_alias(NAME, "production", "1")
    failed = validate.validate(registry, "2", features, hours=48, threshold=0.0)

    assert "skipped" in validate.summary(skipped)
    text = validate.summary(failed)
    assert "**Blocked.**" in text and "| bullish |" in text


def test_main_reads_the_archive_and_exits_by_outcome(registry, tmp_path, capsys):
    write_bars(tmp_path / "raw", make_bars(), "2026-02-01T00:00Z")
    registry.set_registered_model_alias(NAME, "production", "1")
    summary_file = tmp_path / "summary.md"
    args = ["--version", "2", "--raw-root", str(tmp_path / "raw"), "--hours", "48"]

    assert validate.main([*args, "--summary", str(summary_file)]) == 0
    assert "**Passed.**" in summary_file.read_text()
    assert validate.main([*args, "--threshold", "0"]) == 1
