from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.main import create_app


def sample(application: FastAPI, name: str, labels: dict[str, str]) -> float | None:
    return application.state.metrics.registry.get_sample_value(name, labels)


def test_metrics_endpoint_returns_prometheus_text():
    response = TestClient(create_app()).get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "http_requests_total" in response.text
    assert "http_request_duration_seconds" in response.text


def test_request_counter_increments_per_route_and_status():
    application = create_app()
    client = TestClient(application)

    client.get("/health")
    client.get("/health")

    labels = {"method": "GET", "route": "/health", "status": "200"}
    assert sample(application, "http_requests_total", labels) == 2


def test_latency_histogram_records_each_request():
    application = create_app()

    TestClient(application).get("/health")

    labels = {"method": "GET", "route": "/health"}
    assert sample(application, "http_request_duration_seconds_count", labels) == 1


def test_unknown_paths_share_one_unmatched_label():
    application = create_app()
    client = TestClient(application)

    client.get("/favicon.ico")
    client.get("/no-such-path")

    labels = {"method": "GET", "route": "unmatched", "status": "404"}
    assert sample(application, "http_requests_total", labels) == 2


def test_apps_have_independent_metrics():
    first, second = create_app(), create_app()

    TestClient(first).get("/health")

    labels = {"method": "GET", "route": "/health", "status": "200"}
    assert sample(first, "http_requests_total", labels) == 1
    assert sample(second, "http_requests_total", labels) is None
