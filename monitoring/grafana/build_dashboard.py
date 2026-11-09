"""Write the crypto-watch Grafana dashboard (dashboards/crypto-watch.json).

    python3 monitoring/grafana/build_dashboard.py           # rewrite the JSON
    python3 monitoring/grafana/build_dashboard.py --check   # fail if it's out of date (CI)

The JSON is generated so panels stay consistent; edit this file, not the JSON.
Standard library only.
"""

import argparse
import json
import sys
from pathlib import Path

OUTPUT = Path(__file__).parent / "dashboards" / "crypto-watch.json"
DATASOURCE = {"type": "prometheus", "uid": "prometheus"}
ENV = 'job="crypto-watch", env=~"$env"'
REQUESTS = f'http_requests_total{{{ENV}, route!="/metrics"}}'
ERRORS = f'http_requests_total{{{ENV}, status=~"5..", route!="/metrics"}}'
RECORDED = f'shadow_records_total{{{ENV}, result="recorded"}}'


def target(expr: str, legend: str, ref: str = "A", instant: bool = False) -> dict:
    return {
        "datasource": DATASOURCE,
        "expr": expr,
        "legendFormat": legend,
        "refId": ref,
        "instant": instant,
        "range": not instant,
    }


def stat(title: str, targets: list[dict], x: int, y: int, w: int = 6, **options) -> dict:
    """A stat panel; ``names=True`` shows the series names (e.g. versions) instead of values."""
    names = options.pop("names", False)
    return {
        "type": "stat",
        "title": title,
        "datasource": DATASOURCE,
        "gridPos": {"x": x, "y": y, "w": w, "h": 4},
        "targets": targets,
        "options": {
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
            "textMode": "name" if names else "value_and_name",
            "colorMode": "none" if names else "background",
            "graphMode": "none",
            "justifyMode": "auto",
            "orientation": "auto",
        },
        "fieldConfig": {"defaults": options.pop("defaults", {}), "overrides": []},
        **options,
    }


def timeseries(title: str, targets: list[dict], x: int, y: int, unit: str, w: int = 12) -> dict:
    return {
        "type": "timeseries",
        "title": title,
        "datasource": DATASOURCE,
        "gridPos": {"x": x, "y": y, "w": w, "h": 8},
        "targets": targets,
        "options": {
            "legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
            "tooltip": {"mode": "multi", "sort": "none"},
        },
        "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
    }


def dashed(panel: dict, ref: str = "B") -> dict:
    """Draw query ``ref``'s series dashed (e.g. thresholds next to the values)."""
    panel["fieldConfig"]["overrides"].append(
        {
            "matcher": {"id": "byFrameRefID", "options": ref},
            "properties": [{"id": "custom.lineStyle", "value": {"fill": "dash", "dash": [10, 10]}}],
        }
    )
    return panel


def thresholds(*steps: tuple[float | None, str]) -> dict:
    return {
        "mode": "absolute",
        "steps": [{"value": value, "color": color} for value, color in steps],
    }


def dashboard() -> dict:
    panels = [
        stat(
            "Code",
            [target(f"app_info{{{ENV}}}", "{{env}}: {{version}}", instant=True)],
            0,
            0,
            names=True,
        ),
        stat(
            "Serving model",
            [
                target(
                    f'model_info{{{ENV}, role="serving"}}',
                    "{{env}}: {{registry_version}}",
                    instant=True,
                )
            ],
            6,
            0,
            names=True,
        ),
        stat(
            "Champion (staging's shadow test)",
            [
                target(
                    f'model_info{{{ENV}, role="champion"}}',
                    "{{env}}: {{registry_version}}",
                    instant=True,
                )
            ],
            12,
            0,
            names=True,
        ),
        stat(
            "Feature age",
            [target(f"features_age_seconds{{{ENV}}}", "{{env}}", instant=True)],
            18,
            0,
            defaults={
                "unit": "s",
                "thresholds": thresholds((None, "green"), (3600, "orange"), (4500, "red")),
            },
        ),
        timeseries(
            "Request rate (excluding /metrics)",
            [
                target(
                    f"sum by (env, route) (rate({REQUESTS}[5m]))",
                    "{{env}} {{route}}",
                )
            ],
            0,
            4,
            "reqps",
        ),
        timeseries(
            "5xx share of requests",
            [
                target(
                    f"sum by (env) (rate({ERRORS}[5m])) / sum by (env) (rate({REQUESTS}[5m]))",
                    "{{env}}",
                )
            ],
            12,
            4,
            "percentunit",
        ),
        timeseries(
            "/predict latency (SLO: p99 under 200 ms)",
            [
                target(
                    "histogram_quantile(0.5, sum by (env, le) "
                    f'(rate(http_request_duration_seconds_bucket{{{ENV}, route="/predict"}}[5m])))',
                    "{{env}} p50",
                ),
                target(
                    "histogram_quantile(0.99, sum by (env, le) "
                    f'(rate(http_request_duration_seconds_bucket{{{ENV}, route="/predict"}}[5m])))',
                    "{{env}} p99",
                    "B",
                ),
            ],
            0,
            12,
            "s",
        ),
        timeseries(
            "Feature age (live /predict refuses above 75 minutes)",
            [target(f"features_age_seconds{{{ENV}}}", "{{env}}")],
            12,
            12,
            "s",
        ),
        timeseries(
            "Model reloads per hour",
            [
                target(
                    f"sum by (env, result) (increase(model_reloads_total{{{ENV}}}[1h]))",
                    "{{env}} {{result}}",
                )
            ],
            0,
            20,
            "short",
        ),
        timeseries(
            "Shadow test: hours recorded and model errors (per hour)",
            [
                target(
                    f"sum by (env) (increase({RECORDED}[1h]))",
                    "{{env}} recorded",
                ),
                target(
                    f"sum by (env, role) (increase(shadow_model_errors_total{{{ENV}}}[1h]))",
                    "{{env}} {{role}} errors",
                    "B",
                ),
            ],
            12,
            20,
            "short",
        ),
        timeseries(
            "Scrape status and Redis reachable from the API (1 = up)",
            [
                target(f"up{{{ENV}}}", "{{env}} scrape"),
                target(f"online_store_up{{{ENV}}}", "{{env}} Redis", "B"),
            ],
            0,
            28,
            "short",
            w=24,
        ),
        # Production's delayed accuracy and the ops instance (no environment filter).
        timeseries(
            "Production macro-F1, last 7 days of resolved hours (model vs persistence)",
            [target("crypto_watch_macro_f1", "{{predictor}}")],
            0,
            36,
            "short",
        ),
        timeseries(
            "Production predictions: resolved in the window, failed",
            [
                target("crypto_watch_resolved_hours", "resolved hours"),
                target("crypto_watch_failed_predictions", "failed", "B"),
            ],
            12,
            36,
            "short",
        ),
        timeseries(
            "Ops instance: memory available, disk free",
            [
                target(
                    'node_memory_MemAvailable_bytes{job="ops"}'
                    ' / node_memory_MemTotal_bytes{job="ops"}',
                    "memory available",
                ),
                target(
                    'node_filesystem_avail_bytes{job="ops", mountpoint="/"}'
                    ' / node_filesystem_size_bytes{job="ops", mountpoint="/"}',
                    "disk free",
                    "B",
                ),
            ],
            0,
            44,
            "percentunit",
        ),
        timeseries(
            "Ops instance: CPU busy",
            [
                target(
                    '1 - avg(rate(node_cpu_seconds_total{job="ops", mode="idle"}[5m]))',
                    "CPU busy",
                )
            ],
            12,
            44,
            "percentunit",
        ),
        dashed(
            timeseries(
                "Input drift: KS vs training data (dashed: thresholds)",
                [
                    target("crypto_watch_feature_drift_ks", "{{feature}}"),
                    target("crypto_watch_feature_drift_threshold", "{{feature}} threshold", "B"),
                ],
                0,
                52,
                "short",
            )
        ),
        timeseries(
            "Input drift: consecutive hours over the threshold",
            [
                target("crypto_watch_feature_drift_hours", "{{feature}}"),
                target("crypto_watch_drift_required_hours", "alert at", "B"),
            ],
            12,
            52,
            "short",
        ),
    ]
    for number, panel in enumerate(panels, start=1):
        panel["id"] = number
    return {
        "uid": "crypto-watch",
        "title": "crypto-watch",
        "tags": ["crypto-watch"],
        "timezone": "browser",
        "schemaVersion": 39,
        "version": 1,
        "editable": False,
        "refresh": "30s",
        "time": {"from": "now-24h", "to": "now"},
        "templating": {
            "list": [
                {
                    "name": "env",
                    "label": "Environment",
                    "type": "query",
                    "datasource": DATASOURCE,
                    "query": {
                        "query": 'label_values(up{job="crypto-watch"}, env)',
                        "refId": "env",
                    },
                    "definition": 'label_values(up{job="crypto-watch"}, env)',
                    "refresh": 2,
                    "multi": True,
                    "includeAll": True,
                    "current": {"text": "All", "value": "$__all"},
                }
            ]
        },
        "annotations": {"list": []},
        "panels": panels,
    }


def render() -> str:
    return json.dumps(dashboard(), indent=2) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if the JSON is out of date")
    args = parser.parse_args(argv)
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text() != render():
            print(f"{OUTPUT} is out of date: run {Path(__file__).name}", file=sys.stderr)
            return 1
        return 0
    OUTPUT.write_text(render())
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
