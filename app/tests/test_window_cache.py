import time

import fakeredis
import pandas as pd
from fastapi.testclient import TestClient

from app.live import DEFAULT_MAX_AGE, WindowCache
from app.main import create_app
from app.tests.test_live import BAR, NOW, window
from app.tests.test_metrics import sample
from feature_store.online import RedisOnlineStore


def cache_on(server, refresh=60.0) -> tuple[WindowCache, RedisOnlineStore]:
    store = RedisOnlineStore(fakeredis.FakeRedis(server=server))
    return WindowCache(store, "bitcoin", refresh), store


def test_requests_read_memory_not_redis():
    server = fakeredis.FakeServer()
    cache, store = cache_on(server)
    store.write(window())

    assert cache.freshness(NOW, DEFAULT_MAX_AGE).status == "fresh"  # the first read loads it
    server.connected = False  # Redis gone: requests don't notice
    live = cache.freshness(NOW, DEFAULT_MAX_AGE)

    assert live.status == "fresh"
    assert live.window.bar_time == BAR


def test_a_failed_refresh_keeps_the_window_and_says_so():
    server = fakeredis.FakeServer()
    cache, store = cache_on(server)
    store.write(window())
    cache.refresh()

    server.connected = False
    assert cache.refresh() == "unavailable"

    assert cache.store_status == "unavailable"
    assert cache.freshness(NOW, DEFAULT_MAX_AGE).status == "fresh"


def test_the_kept_window_still_goes_stale():
    server = fakeredis.FakeServer()
    cache, store = cache_on(server)
    store.write(window())
    cache.refresh()
    server.connected = False
    cache.refresh()

    later = NOW + pd.Timedelta("2h")

    assert cache.freshness(later, DEFAULT_MAX_AGE).status == "stale"


def test_a_new_hour_arrives_with_the_next_refresh():
    server = fakeredis.FakeServer()
    cache, store = cache_on(server)
    store.write(window())
    cache.refresh()
    store.write(window(bar_time=BAR + pd.Timedelta("1h")))

    assert cache.freshness(NOW, DEFAULT_MAX_AGE).window.bar_time == BAR  # not yet
    cache.refresh()
    assert cache.freshness(NOW, DEFAULT_MAX_AGE).window.bar_time == BAR + pd.Timedelta("1h")


def test_no_window_ever_and_redis_down_is_unavailable():
    server = fakeredis.FakeServer()
    server.connected = False
    cache, _ = cache_on(server)

    assert cache.freshness(NOW, DEFAULT_MAX_AGE).status == "unavailable"


def test_redis_up_but_empty_is_missing():
    cache, _ = cache_on(fakeredis.FakeServer())

    assert cache.freshness(NOW, DEFAULT_MAX_AGE).status == "missing"
    assert cache.store_status == "missing"


def test_without_redis_configured():
    cache = WindowCache(None, "bitcoin")

    assert cache.freshness(NOW, DEFAULT_MAX_AGE).status == "not_configured"


# ---- In the app ----


def app_with_cache(server, monkeypatch, model_artifact, now=NOW):
    monkeypatch.setenv("WINDOW_REFRESH_SECONDS", "60")
    store = RedisOnlineStore(fakeredis.FakeRedis(server=server))
    store.write(window())
    clock = {"now": now}
    application = create_app(model_artifact, online_store=store, clock=lambda: clock["now"])
    return application, TestClient(application), clock


def test_predict_keeps_working_while_redis_is_down(model_artifact, monkeypatch):
    server = fakeredis.FakeServer()
    application, client, clock = app_with_cache(server, monkeypatch, model_artifact)
    assert client.post("/predict").status_code == 200

    server.connected = False
    application.state.window_cache.refresh()  # what the background loop does
    start = time.monotonic()
    response = client.post("/predict")

    assert response.status_code == 200
    assert time.monotonic() - start < 1.0
    features = client.get("/health").json()["features"]
    assert (features["status"], features["store"]) == ("fresh", "unavailable")
    client.get("/metrics")
    assert sample(application, "online_store_up", {}) == 0

    clock["now"] = NOW + pd.Timedelta("2h")  # the kept window has gone stale
    assert client.post("/predict").status_code == 503


def test_online_store_up_while_redis_answers(model_artifact, monkeypatch):
    application, client, _ = app_with_cache(fakeredis.FakeServer(), monkeypatch, model_artifact)

    client.get("/metrics")

    assert sample(application, "online_store_up", {}) == 1
    assert client.get("/health").json()["features"]["store"] == "ok"


def test_the_window_refreshes_in_the_background(model_artifact, monkeypatch):
    server = fakeredis.FakeServer()
    application, _, _ = app_with_cache(server, monkeypatch, model_artifact)
    application.state.window_loop.interval = 0.05
    store = RedisOnlineStore(fakeredis.FakeRedis(server=server))

    with TestClient(application) as client:
        client.get("/health")
        store.write(window(bar_time=BAR + pd.Timedelta("1h")))
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if client.get("/health").json()["features"]["bar_time"].startswith("2026-11-06T15"):
                break
            time.sleep(0.05)

    assert pd.Timestamp(client.get("/health").json()["features"]["bar_time"]) == BAR + pd.Timedelta(
        "1h"
    )
