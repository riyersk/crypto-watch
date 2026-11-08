"""Smoke test a running crypto-watch container.

Standard library only, so it runs on a bare CI runner or server:
    python3 scripts/smoke_test.py http://127.0.0.1:8000 --expect-model
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

REGIMES = {"bearish", "flat", "bullish"}


def request(url: str, body: dict | None = None, post: bool = False) -> tuple[int, dict]:
    """GET, or POST when ``body`` is given or ``post`` is set (an empty POST body)."""
    data = json.dumps(body).encode() if body is not None else (b"" if post else None)
    req = urllib.request.Request(url, data=data, headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as err:
        return err.code, json.load(err)


def wait_for_health(base_url: str, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        try:
            status, health = request(f"{base_url}/health")
            if status == 200:
                return health
        except (urllib.error.URLError, ConnectionError):
            pass
        if time.monotonic() > deadline:
            raise SystemExit(f"FAIL: {base_url}/health not ready after {timeout:.0f}s")
        time.sleep(1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base_url")
    parser.add_argument("--expect-model", action="store_true", help="require a loaded model")
    parser.add_argument("--seq-len", type=int, default=24)
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    health = wait_for_health(base, args.timeout)
    print(f"health: {health}")
    if health.get("status") != "ok":
        raise SystemExit("FAIL: /health status is not ok")

    window = [[0.0, 0.0, 0.01, 50.0, 0.0, 0.0, 0.0]] * args.seq_len
    status, prediction = request(f"{base}/predict", {"features": window})
    print(f"predict: {status} {prediction}")
    if args.expect_model:
        if health.get("model_version") is None:
            raise SystemExit("FAIL: no model loaded")
        if status != 200 or prediction.get("regime") not in REGIMES:
            raise SystemExit("FAIL: /predict did not return a regime")
        if abs(sum(prediction["probabilities"].values()) - 1.0) > 1e-4:
            raise SystemExit("FAIL: probabilities don't sum to 1")
    elif status != 503:
        raise SystemExit(f"FAIL: expected 503 without a model, got {status}")

    # Live prediction: 200 with fresh features and a model, otherwise 503 with a reason.
    features = health.get("features", {}).get("status")
    status, live = request(f"{base}/predict", post=True)
    print(f"live predict (features {features}): {status} {live}")
    expected = 200 if args.expect_model and features == "fresh" else 503
    if status != expected:
        raise SystemExit(f"FAIL: live /predict returned {status}, expected {expected}")

    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
