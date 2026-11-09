"""Prometheus metrics for the API."""

import math
import time
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# Label used for requests that don't match any route (e.g. /favicon.ico),
# so unknown URLs can't create an unbounded number of metric series.
UNMATCHED_ROUTE = "unmatched"


class HttpMetrics:
    """HTTP request metrics on their own registry.

    A per-app registry keeps tests isolated; the global default registry would
    reject duplicate metric names when more than one app is created.
    """

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "http_requests",
            "Total HTTP requests.",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "http_request_duration_seconds",
            "HTTP request latency in seconds.",
            ["method", "route"],
            registry=self.registry,
        )

        self.reloads = Counter(
            "model_reloads",
            "Model reloads by result: reloaded, unchanged or rejected.",
            ["result"],
            registry=self.registry,
        )
        self.model_info = Gauge(
            "model_info",
            "The model each role serves (value always 1).",
            ["role", "version", "registry_version"],
            registry=self.registry,
        )
        self.model_loaded = Gauge(
            "model_loaded_timestamp_seconds",
            "When each role's model was loaded (Unix time).",
            ["role"],
            registry=self.registry,
        )

        self.app_info = Gauge(
            "app_info",
            "The running code: release and commit (value always 1).",
            ["version", "commit"],
            registry=self.registry,
        )
        self.features_age = Gauge(
            "features_age_seconds",
            "Seconds since the newest hour in the online store closed (NaN when there's none).",
            registry=self.registry,
        )
        self.online_store_up = Gauge(
            "online_store_up",
            "1 when the API's last read from Redis worked (the window is served from memory).",
            registry=self.registry,
        )
        self.features_available = Gauge(
            "features_available",
            "1 when the online store returned a window (fresh or stale), else 0.",
            registry=self.registry,
        )

        self.shadow_records = Counter(
            "shadow_records",
            "Shadow test checks by result: recorded, already_recorded, decided, "
            "no_features, no_challenger or error.",
            ["result"],
            registry=self.registry,
        )
        self.shadow_errors = Counter(
            "shadow_model_errors",
            "Recorded hours where a model failed to score, by role (challenger or champion).",
            ["role"],
            registry=self.registry,
        )
        self.shadow_last_bar = Gauge(
            "shadow_last_bar_timestamp_seconds",
            "Close of the newest hour the shadow test recorded (Unix time).",
            registry=self.registry,
        )

        self.prediction_records = Counter(
            "prediction_log_records",
            "Prediction log checks by result: recorded, already_recorded, no_features, "
            "no_model or error.",
            ["result"],
            registry=self.registry,
        )

        self._model_labels: dict[str, tuple[str, str, str]] = {}

    def set_model(self, role: str, version: str, registry_version: str | None, loaded_at) -> None:
        """Record the model a role now serves, replacing what it served before."""
        labels = (role, version, registry_version or "")
        previous = self._model_labels.get(role)
        if previous is not None and previous != labels:
            self.model_info.remove(*previous)  # one series per role
        self.model_info.labels(*labels).set(1)
        self._model_labels[role] = labels
        self.model_loaded.labels(role).set(loaded_at.timestamp())

    def set_features(self, status: str, age_seconds: float | None) -> None:
        """Record the online store's state, read when Prometheus scrapes."""
        self.features_available.set(1 if status in ("fresh", "stale") else 0)
        self.features_age.set(math.nan if age_seconds is None else age_seconds)

    def render(self) -> Response:
        """Return all metrics in Prometheus text format."""
        return Response(generate_latest(self.registry), media_type=CONTENT_TYPE_LATEST)


def route_template(request: Request) -> str:
    """Return the matched route's path template (e.g. /items/{id}), not the raw URL."""
    route = request.scope.get("route")
    return getattr(route, "path", UNMATCHED_ROUTE)


def instrument(app: FastAPI, metrics: HttpMetrics) -> None:
    """Record count and latency for every request handled by the app."""

    @app.middleware("http")
    async def record_metrics(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        status = "500"  # stays 500 if the handler raises
        try:
            response = await call_next(request)
            status = str(response.status_code)
            return response
        finally:
            route = route_template(request)
            metrics.latency.labels(request.method, route).observe(time.perf_counter() - start)
            metrics.requests.labels(request.method, route, status).inc()
