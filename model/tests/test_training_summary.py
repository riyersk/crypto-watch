import json

from model import train
from model.labels import LabelConfig
from model.tests.test_train import FAST, make_bars
from scripts import training_summary

DATA = {
    "source": "raw_archive",
    "as_of": "2026-11-06T15:54:14+00:00",
    "first_bar": "2026-08-06T01:00:00+00:00",
    "last_bar": "2026-11-06T15:00:00+00:00",
}


def saved_run(tmp_path, tracked: dict | None = None):
    result = train.train_model(make_bars(), LabelConfig(), FAST)
    train.save_artifact(result, LabelConfig(), FAST, tmp_path, DATA)
    if tracked is not None:
        (tmp_path / "mlflow.json").write_text(json.dumps(tracked))
    return tmp_path


def test_summary_has_the_results_table_and_data(tmp_path):
    text = training_summary.summary(saved_run(tmp_path), "http://localhost:5001")

    assert "| **model** |" in text and "| persistence |" in text and "| always_flat |" in text
    assert "as of `2026-11-06T15:54:14+00:00`" in text
    assert "Not tracked in MLflow." in text


def test_summary_links_the_mlflow_run_and_version(tmp_path):
    tracked = {
        "run_id": "abc123",
        "experiment_id": "1",
        "gate_passed": True,
        "gate_detail": "test macro-F1 0.4716 beats persistence 0.3743",
        "model_version": "2",
    }

    text = training_summary.summary(saved_run(tmp_path, tracked), "http://localhost:5001")

    assert "Evaluation gate passed" in text
    assert "version **2**" in text
    assert "(http://localhost:5001/#/experiments/1/runs/abc123)" in text


def test_failed_gate_is_called_out(tmp_path, capsys):
    tracked = {
        "run_id": "abc123",
        "experiment_id": "1",
        "gate_passed": False,
        "gate_detail": "test macro-F1 0.30 does not beat persistence 0.37",
        "model_version": None,
    }
    saved_run(tmp_path, tracked)

    assert training_summary.main([str(tmp_path)]) == 0

    out = capsys.readouterr().out
    assert "Evaluation gate **failed**" in out and "Registered" not in out
