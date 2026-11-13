"""Is MLflow answering real requests? A readiness probe for the model registry.

MLflow's own ``/health`` only says the web server is up: on 2026-11-12 it kept
answering 200 for 8 hours while every API call took over 10 seconds
(docs/ops/resilience-exercises.md). So every minute, on the ops instance, this
makes the call serving actually depends on, resolving ``@production`` with the
read-only ``reader`` account, and times it. The result goes to a metrics file
for node_exporter; the ``MLflowUnavailable`` and ``MLflowSlow`` alerts read it.

    uv run python -m model.mlflow_probe \\
        --textfile /var/lib/node_exporter/textfile/crypto_watch_mlflow.prom

MLflow access comes from MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME and
MLFLOW_TRACKING_PASSWORD. A failed request is a result, not an error: the job
exits 0 so systemd doesn't mark it failed every minute while MLflow is down.
"""

import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import requests
from prometheus_client import CollectorRegistry, Gauge, write_to_textfile

from app.registry import ModelRef, RegistryClient, RegistryError

# Not imported from model.tracking: that pulls in MLflow itself, which a job
# running every minute shouldn't load just to make one HTTP request.
MODEL_URI = "models:/crypto-watch-regime@production"
PRODUCTION = ModelRef.parse(MODEL_URI)


@dataclass(frozen=True)
class Probe:
    up: bool  # the alias lookup answered successfully within the client's timeout
    seconds: float  # how long it took (or until it failed)
    version: str | None  # the version @production points to
    error: str | None


def probe(
    client: RegistryClient,
    ref: ModelRef = PRODUCTION,
    clock: Callable[[], float] = time.monotonic,
) -> Probe:
    """Resolve the alias once, timed."""
    start = clock()
    try:
        info = client.alias_version(ref)
        return Probe(True, clock() - start, str(info["version"]), None)
    except (requests.RequestException, RegistryError, KeyError, ValueError) as err:
        return Probe(False, clock() - start, None, f"{type(err).__name__}: {err}")


def write_metrics(result: Probe, path: Path, now: float) -> None:
    """Write the result for node_exporter's textfile collector (atomically)."""
    registry = CollectorRegistry()

    def gauge(name: str, doc: str) -> Gauge:
        return Gauge(name, doc, registry=registry)

    gauge(
        "crypto_watch_mlflow_api_up",
        "1 if resolving @production through MLflow's API succeeded, else 0.",
    ).set(1 if result.up else 0)
    gauge(
        "crypto_watch_mlflow_api_seconds",
        "How long resolving @production took (until the failure, if it failed).",
    ).set(result.seconds)
    gauge(
        "crypto_watch_mlflow_probe_last_run_timestamp_seconds",
        "When the MLflow probe last ran (Unix time).",
    ).set(now)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_to_textfile(str(path), registry)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-uri", default=MODEL_URI, help="the alias to resolve")
    parser.add_argument("--textfile", type=Path, help="write Prometheus metrics here")
    args = parser.parse_args(argv)

    result = probe(RegistryClient.from_env(), ModelRef.parse(args.model_uri))
    if args.textfile:
        write_metrics(result, args.textfile, time.time())
    print(json.dumps(asdict(result)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
