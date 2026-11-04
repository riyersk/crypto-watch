"""Prometheus metrics for the API."""

import time
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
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
