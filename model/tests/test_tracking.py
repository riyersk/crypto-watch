import json
import os

import mlflow
import mlflow.tracking.fluent
import pandas as pd
import pytest
from mlflow import MlflowClient

from model import tracking, train
from model.labels import LabelConfig
from model.tests.test_train import FAST, make_bars

DATA = {"source": "raw_archive", "as_of": "2026-11-06T00:00:00+00:00", "first_bar": "x"}


def metrics(model_f1: float, flat: float = 0.30, persistence: float = 0.37) -> dict:
    return {
        "model": {"macro_f1": model_f1},
        "baselines": {"always_flat": {"macro_f1": flat}, "persistence": {"macro_f1": persistence}},
    }


@pytest.mark.parametrize(
    ("model_f1", "margin", "passed"),
    [(0.40, 0.0, True), (0.37, 0.0, False), (0.36, 0.0, False), (0.40, 0.05, False)],
)
def test_gate_requires_beating_every_baseline(model_f1, margin, passed):
    ok, detail = tracking.evaluation_gate(metrics(model_f1), margin)

    assert ok is passed
    assert "persistence 0.3700" in detail


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    output_dir = tmp_path_factory.mktemp("artifacts")
    result = train.train_model(make_bars(), LabelConfig(), FAST)
    train.save_artifact(result, LabelConfig(), FAST, output_dir, DATA)
    return output_dir, result


@pytest.fixture
def tracking_uri(tmp_path, monkeypatch):
    """A throwaway local MLflow store; MLflow's global state is reset afterwards.

    MLflow 3 refuses its file-based store unless asked; the database store
    needs the full mlflow package, which the train group doesn't install. The
    file store behaves the same for everything these tests check.
    """
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    uri = (tmp_path / "mlruns").as_uri()
    yield uri
    # set_tracking_uri and set_experiment also set environment variables.
    mlflow.set_tracking_uri(None)
    mlflow.tracking.fluent._active_experiment_id = None
    os.environ.pop("MLFLOW_EXPERIMENT_ID", None)


def log(trained, tracking_uri, **kwargs):
    output_dir, result = trained
    return tracking.log_training_run(
        output_dir, result, LabelConfig(), FAST, DATA, tracking_uri=tracking_uri, **kwargs
    )


def test_run_records_params_metrics_lineage_and_files(trained, tracking_uri):
    tracked = log(trained, tracking_uri, margin=1.0)  # gate fails: nothing registered

    client = MlflowClient(tracking_uri)
    run = client.get_run(tracked.run_id)
    assert run.data.params["train.seq_len"] == str(FAST.seq_len)
    assert run.data.params["label.horizon_bars"] == "6"
    assert run.data.params["data.as_of"] == DATA["as_of"]
    assert {"test_macro_f1", "baseline_persistence_macro_f1", "test_f1_bullish"} <= set(
        run.data.metrics
    )
    assert run.data.tags["evaluation"] == "failed"
    assert run.data.tags["git_commit"]
    history = client.get_metric_history(tracked.run_id, "val_macro_f1")
    assert [m.step for m in history] == list(range(1, len(trained[1].history) + 1))
    files = {f.path for f in client.list_artifacts(tracked.run_id)}
    assert files == {"metrics.json", "model"}
    assert [f.path for f in client.list_artifacts(tracked.run_id, "model")] == ["model/model.pt"]


def test_failed_gate_registers_nothing(trained, tracking_uri):
    tracked = log(trained, tracking_uri, margin=1.0)

    assert not tracked.gate_passed and tracked.model_version is None
    assert MlflowClient(tracking_uri).search_registered_models() == []


def test_passed_gate_registers_a_version_without_an_alias(trained, tracking_uri):
    first = log(trained, tracking_uri, margin=-1.0)
    second = log(trained, tracking_uri, margin=-1.0)

    assert (first.model_version, second.model_version) == ("1", "2")
    client = MlflowClient(tracking_uri)
    version = client.get_model_version(tracking.REGISTERED_MODEL, "2")
    assert version.run_id == second.run_id
    assert version.source.endswith("/model")
    assert version.tags["evaluation"] == "passed"
    assert version.aliases == []  # the pipeline moves aliases, not training


def test_result_is_saved_next_to_the_model(trained, tracking_uri):
    tracked = log(trained, tracking_uri, margin=-1.0)

    saved = json.loads((trained[0] / "mlflow.json").read_text())
    assert saved["run_id"] == tracked.run_id
    assert saved["model_version"] == tracked.model_version
    assert saved["gate_passed"] is True


def test_registering_can_be_turned_off(trained, tracking_uri):
    tracked = log(trained, tracking_uri, margin=-1.0, register=False)

    assert tracked.gate_passed and tracked.model_version is None


def test_git_commit_prefers_github_sha(monkeypatch):
    monkeypatch.setenv("GITHUB_SHA", "abc123")

    assert tracking.git_commit() == "abc123"


def test_main_tracks_when_a_tracking_uri_is_given(tmp_path, tracking_uri, capsys):
    bars = make_bars()
    raw = pd.DataFrame(
        {"timestamp": bars.index, "price": bars.price.to_numpy(), "volume": bars.volume.to_numpy()}
    )
    raw.to_parquet(tmp_path / "raw.parquet", index=False)

    train.main(
        ["--data", str(tmp_path / "raw.parquet"), "--output-dir", str(tmp_path / "out")]
        + ["--max-epochs", "1", "--seq-len", "12", "--hidden-size", "4"]
        + ["--tracking-uri", tracking_uri, "--no-register"]
    )

    assert "MLflow run" in capsys.readouterr().out
    assert MlflowClient(tracking_uri).search_registered_models() == []
