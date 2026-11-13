import json

import pytest
import requests
from prometheus_client.parser import text_string_to_metric_families

from app.registry import RegistryClient
from app.tests.test_registry import BASE, FakeMlflow
from model import mlflow_probe


class SlowMlflow(FakeMlflow):
    """Answers, or times out like an overloaded server."""

    def __init__(self) -> None:
        super().__init__()
        self.timing_out = False

    def get(self, url, **kwargs):
        if self.timing_out:
            raise requests.ReadTimeout("Read timed out. (read timeout=10)")
        return super().get(url, **kwargs)


@pytest.fixture
def server():
    server = SlowMlflow()
    server.point("12", "run12", b"model")
    return server


def ticking(*times):
    """A clock that returns these times in order."""
    values = iter(times)
    return lambda: next(values)


def test_a_working_registry_is_up_with_the_time_it_took(server):
    client = RegistryClient(BASE, "reader", "secret", http=server)

    result = mlflow_probe.probe(client, clock=ticking(100.0, 100.25))

    assert result == mlflow_probe.Probe(True, 0.25, "12", None)


def test_the_lookup_uses_the_reader_account_and_a_timeout(server):
    mlflow_probe.probe(RegistryClient(BASE, "reader", "secret", http=server))

    ((url, kwargs),) = server.calls
    assert kwargs["params"] == {"name": "crypto-watch-regime", "alias": "production"}
    assert kwargs["auth"] == ("reader", "secret") and kwargs["timeout"] > 0


def test_a_timeout_is_down_not_an_exception(server):
    server.timing_out = True
    client = RegistryClient(BASE, "reader", "secret", http=server)

    result = mlflow_probe.probe(client, clock=ticking(0.0, 10.0))

    assert not result.up and result.seconds == 10.0
    assert "ReadTimeout" in result.error


def test_an_unreachable_or_erroring_registry_is_down(server):
    server.down = True
    assert not mlflow_probe.probe(RegistryClient(BASE, http=server)).up

    server.down, server.version = False, None  # the alias doesn't exist: 404
    assert not mlflow_probe.probe(RegistryClient(BASE, http=server)).up


def metrics(path):
    return {
        s.name: s.value
        for family in text_string_to_metric_families(path.read_text())
        for s in family.samples
    }


def test_metrics_record_up_time_taken_and_when(tmp_path):
    path = tmp_path / "textfile" / "crypto_watch_mlflow.prom"

    mlflow_probe.write_metrics(mlflow_probe.Probe(False, 10.0, None, "x"), path, 1_700_000_000)

    assert metrics(path) == {
        "crypto_watch_mlflow_api_up": 0,
        "crypto_watch_mlflow_api_seconds": 10.0,
        "crypto_watch_mlflow_probe_last_run_timestamp_seconds": 1_700_000_000,
    }


def test_main_exits_0_even_when_mlflow_is_down(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")  # nothing listens
    path = tmp_path / "mlflow.prom"

    assert mlflow_probe.main(["--textfile", str(path)]) == 0

    assert json.loads(capsys.readouterr().out)["up"] is False
    assert metrics(path)["crypto_watch_mlflow_api_up"] == 0
