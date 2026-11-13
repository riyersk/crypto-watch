import math

import fakeredis
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.main import create_app
from app.tests.test_live import BAR, NOW, window
from feature_store.online import RedisOnlineStore


def sample(application: FastAPI, name: str, labels: dict[str, str]) -> float | None:
    return application.state.metrics.registry.get_sample_value(name, labels)


def test_metrics_endpoint_returns_prometheus_text():
    response = TestClient(create_app()).get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "http_requests_total" in response.text
    assert "http_request_duration_seconds" in response.text


def test_request_counter_increments_per_route_and_status(model_artifact):
    application = create_app(model_artifact)
    client = TestClient(application)

    client.get("/health")
    client.get("/health")

    labels = {"method": "GET", "route": "/health", "status": "200"}
    assert sample(application, "http_requests_total", labels) == 2


def test_latency_histogram_records_each_request(model_artifact):
    application = create_app(model_artifact)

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


def test_apps_have_independent_metrics(model_artifact):
    first, second = create_app(model_artifact), create_app(model_artifact)

    TestClient(first).get("/health")

    labels = {"method": "GET", "route": "/health", "status": "200"}
    assert sample(first, "http_requests_total", labels) == 1
    assert sample(second, "http_requests_total", labels) is None


def test_app_info_reports_the_release_and_commit(monkeypatch):
    monkeypatch.setenv("APP_VERSION", "v1.3.0")
    monkeypatch.setenv("APP_COMMIT", "abc123")
    application = create_app()

    assert sample(application, "app_info", {"version": "v1.3.0", "commit": "abc123"}) == 1


def test_feature_gauges_without_an_online_store():
    application = create_app()

    TestClient(application).get("/metrics")

    assert sample(application, "features_available", {}) == 0
    assert math.isnan(sample(application, "features_age_seconds", {}))


def test_feature_gauges_are_read_at_scrape_time():
    store = RedisOnlineStore(fakeredis.FakeRedis())
    store.write(window())
    now = {"t": NOW}
    application = create_app(online_store=store, clock=lambda: now["t"])
    client = TestClient(application)

    client.get("/metrics")
    assert sample(application, "features_available", {}) == 1
    assert sample(application, "features_age_seconds", {}) == (NOW - BAR).total_seconds()

    now["t"] = NOW + pd.Timedelta("2h")  # stale is still available, just old
    client.get("/metrics")
    assert sample(application, "features_available", {}) == 1
    assert sample(application, "features_age_seconds", {}) == (now["t"] - BAR).total_seconds()
