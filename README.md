# crypto-watch

[![ci-code](https://github.com/siyer5_ncstate/crypto-watch/actions/workflows/ci-code.yml/badge.svg?branch=develop)](https://github.com/siyer5_ncstate/crypto-watch/actions/workflows/ci-code.yml)

Resilient ML model serving with dual-stream CI/CD.

## To the grader

Where each of the course's required elements is in this repository:

| Requirement | Where | How it's met |
|---|---|---|
| GitHub Actions | [`.github/workflows/`](.github/workflows/) | Nine workflows: CI and CD for code ([`ci-code.yml`](.github/workflows/ci-code.yml), [`cd-code.yml`](.github/workflows/cd-code.yml)), retraining and model delivery ([`ct-model.yml`](.github/workflows/ct-model.yml), [`train.yml`](.github/workflows/train.yml), [`cd-model.yml`](.github/workflows/cd-model.yml)), deployment ([`deploy.yml`](.github/workflows/deploy.yml), [`configure-env.yml`](.github/workflows/configure-env.yml)), the chaos suite ([`chaos.yml`](.github/workflows/chaos.yml)) and drift monitoring ([`monitor.yml`](.github/workflows/monitor.yml)). |
| A linting step | [`ci-code.yml`, job `lint`](.github/workflows/ci-code.yml#L17) | Ruff lint and a Ruff format check on every PR into `develop` and every release branch push. Settings in [`pyproject.toml`](pyproject.toml). |
| A testing step | [`ci-code.yml`, jobs `test` and `model-regression`](.github/workflows/ci-code.yml#L60) | Pytest with a coverage gate (fails under 80%), a model regression check, and a Docker smoke test that makes real predictions against the built image (job `docker`). |
| Secret management through GitHub | [`deploy.yml`](.github/workflows/deploy.yml), [`configure-env.yml`](.github/workflows/configure-env.yml), setup in [`docs/ops/ansible.md`](docs/ops/ansible.md) | Passwords, the deploy SSH key and tokens are GitHub environment secrets (`staging`, `production`) and repository secrets, read only as `${{ secrets.* }}`. Nothing secret is in the repository; AWS access uses instance roles, not keys. |
| An Ansible playbook to configure a staging / test environment | [`ansible/playbooks/configure_env.yml`](ansible/playbooks/configure_env.yml), role [`ansible/roles/host/`](ansible/roles/host/) | Installs and configures Docker, Nginx, the model cache and the app's settings on the staging (and production) host. Idempotent; run by [`configure-env.yml`](.github/workflows/configure-env.yml). Inventory in [`ansible/inventory/hosts.yml`](ansible/inventory/hosts.yml). |
| Branch protection rules | [`ops/github/ruleset-main.json`](ops/github/ruleset-main.json), [`ops/github/ruleset-release.json`](ops/github/ruleset-release.json) | `main` accepts only PRs whose last commit passed staging (required checks `staging-deploy` and `chaos-suite`), merge commits only. `develop`, the default branch, is protected in the repository settings: PR required, with required checks `lint`, `test`, `model-regression`, `docker` and `data`. |
| A release branch trigger | [`cd-code.yml`, `on: push`](.github/workflows/cd-code.yml#L17) | Pushing `release/**` or `hotfix/**` starts delivery: CI, build the image once, deploy to staging, chaos gate, then the merge into `main` deploys that same image to production. |
| A deployment strategy | [`ansible/playbooks/deploy.yml`](ansible/playbooks/deploy.yml), [`nginx-upstream.conf.j2`](ansible/roles/host/templates/nginx-upstream.conf.j2) | Blue/green ("big flip"): the new image starts in the idle slot, is checked (health and a real prediction), then Nginx switches all traffic to it, keeping the old slot as a backup for rollback. Models are hot-swapped separately after a shadow test ([`cd-model.yml`](.github/workflows/cd-model.yml)). |
| Deployment in a container | [`Dockerfile`](Dockerfile), [`ansible/playbooks/deploy.yml`](ansible/playbooks/deploy.yml) | The API runs as a Docker container, built once per release and pushed to GHCR by digest; staging and production run that exact image. |

The [project proposal](docs/project_proposal.md), the [status report](status_report.md) and [`docs/ops/`](docs/ops/) describe the design and how each part was set up.


A PyTorch LSTM classifies the cryptocurrency market regime (**bullish / bearish / flat**) from a live CoinGecko price stream. Code and model are released on independent, fully automated pipelines. Each passes its own gates in staging before reaching production, where new models are hot-swapped into the running service without a redeploy. A chaos and resilience suite gates every code release.

![Pipeline overview](docs/pipeline.png)

## Status

✅ Complete (CSC 519 DevOps course project, fall 2026). Running in production at [dypeja00c50kn.cloudfront.net](https://dypeja00c50kn.cloudfront.net); the latest version is under [Releases](https://github.com/siyer5_ncstate/crypto-watch/releases). See the [project proposal](docs/project_proposal.md) for the full design and 4-week plan, and the [status report](status_report.md) for how it went.

## Stack

FastAPI · PyTorch · MLflow · Feast (SQLite + Redis) · Docker / GHCR · Ansible · GitHub Actions · CML (GPU) · Prometheus + Grafana · k6

## Local development

Requires [uv](https://docs.astral.sh/uv/) (`brew install uv`). uv installs Python 3.12 automatically if needed.

```bash
uv sync                    # create .venv and install dependencies
uv run pytest              # run tests
uv run pytest --cov        # run tests with coverage (CI requires 80%)
uv run ruff check          # lint
uv run ruff format         # format
uv run uvicorn app.main:app --reload   # run the API at http://127.0.0.1:8000 (docs at /docs)
```

In VS Code, install the recommended extensions when prompted and select `.venv` as the Python interpreter.

## Data

All market data lands in an append-only **raw archive** in S3 (`s3://crypto-watch-457663127228/raw/`), partitioned by source, granularity, coin and date. Each row records when it was received, so any past state can be reproduced. The live streamer on the ops instance updates it every 5 minutes, filling any gaps after an outage, and keeps the online feature store current (see [docs/ops/archive.md](docs/ops/archive.md)); everything else reads it.

```bash
aws login --profile crypto-watch                                          # see docs/ops/aws.md
aws s3 sync s3://crypto-watch-457663127228/raw data/raw --profile crypto-watch
```

The original 90-day backfill (`data/raw/bitcoin_hourly_90d.parquet`) is also versioned with [DVC](https://dvc.org/): `uv run dvc pull` fetches it, and CI checks that every DVC-tracked file is in S3. To refetch it from CoinGecko, put your key in `.env` (copy `.env.example`) and run `uv run --env-file .env python -m streamer.backfill`.

## Feature store

`feature_store/` gives training and serving the same features from one code path:

- **Offline** (`feature_store.offline`): hourly bars and features computed from the raw archive. With `as_of`, only data received by then is used, so a training set, a backtest or a past online window can be rebuilt exactly. Training loads its data through it.
- **Online** (`feature_store.online`): Redis holds the latest window of raw feature rows per coin (24 hours × 7 features), with the hour it ends at and when it was written.
- **Materialize** (`feature_store.materialize`): computes the window ending at the newest completed hour with the offline code and writes it to Redis. If that hour has no full window (for example after an outage), nothing is written, so serving can tell the features are stale.

```bash
docker run -d --name redis -p 6379:6379 redis:8   # local Redis
uv run python -m feature_store.materialize --coin bitcoin   # REDIS_URL, default redis://localhost:6379/0
```

Parity tests (`feature_store/tests/test_parity.py`) check that the window served as of a past hour equals the window training built for that hour. Tests use `fakeredis`, so no Redis server is needed.

## Training (CPU)

```bash
uv run python -m model.dataset   # dataset size and class balance (hourly data in the raw archive)
uv run python -m model.train     # train, compare with baselines, save to artifacts/
uv run python -m model.train --as-of 2026-11-05T00:00Z   # only data received by then (reproducible)
```

Without `--as-of`, training pins it to the current time and records it, with the first and last bar used, in `artifacts/model.pt` and `metrics.json`, so any run can be rebuilt with `--as-of`. `model.train` prints test-period macro-F1, per-class precision/recall and a confusion matrix for the LSTM next to two baselines (always "flat", and repeating the last 6 hours' regime). The trained model, feature scaling, configs and metrics are saved to `artifacts/` (not committed).

**Tracking in MLflow.** With `MLFLOW_TRACKING_URI` set (plus `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`; see [docs/ops/mlflow.md](docs/ops/mlflow.md)), each run is also logged to MLflow: parameters, metrics with the baselines, per-epoch history, data lineage (`as_of`, first and last bar), the git commit, and the model file. If the model beats every baseline on test macro-F1, it's registered as a new version of `crypto-watch-regime`, tagged `evaluation=passed`. Training never moves the `staging` or `production` aliases; the retraining pipeline does. `--no-register` logs without registering.

```bash
ssh -N -L 5001:127.0.0.1:5000 crypto-ops &          # tunnel to the MLflow server
MLFLOW_TRACKING_URI=http://localhost:5001 MLFLOW_TRACKING_USERNAME=pipeline \
  MLFLOW_TRACKING_PASSWORD=... uv run python -m model.train
```

## Training in CI and retraining

- `gh workflow run train.yml` trains on an on-demand EC2 GPU (g4dn.xlarge) that registers itself as a one-job runner and terminates afterwards, with a 2-hour hard cap; `--field device=cpu` trains on the CI runner instead. The run is logged to MLflow and the results table appears on the run's summary page. Setup and guardrails: [docs/ops/gpu.md](docs/ops/gpu.md).
- `ct-model.yml` retrains daily, on a drift alert, or by hand: train, evaluation gate, KS test against `production`, then `staging` moves to the new version. See [docs/ops/retraining.md](docs/ops/retraining.md).
- `cd-model.yml` takes that version to production: reload staging, a health check on production's code, a 72-hour shadow test against the production model, then promotion with an automatic rollback. See [docs/ops/retraining.md](docs/ops/retraining.md#after-staging-cd-modelyml).
- Locally, `model.train --device cuda` trains on a GPU if PyTorch has one.

## Staging and production

Two hosts run the API, one per environment ([docs/ops/hosts.md](docs/ops/hosts.md)). Ansible configures them (`gh workflow run configure-env.yml --field environment=staging`; see [docs/ops/ansible.md](docs/ops/ansible.md)), with secrets from GitHub Environments. Deploys are blue/green with an instant rollback (`gh workflow run deploy.yml --field environment=staging`; see [docs/ops/deploy.md](docs/ops/deploy.md)). Pushing a `release/vX.Y.Z` branch takes it through staging to production automatically ([docs/ops/releases.md](docs/ops/releases.md)).

## Monitoring

Prometheus on the ops instance scrapes both environments and evaluates the alert rules; Grafana shows one dashboard for both, through an SSH tunnel (`ssh -N -L 3000:127.0.0.1:3000 crypto-ops`, then <http://localhost:3000>). Config, rules and the dashboard are in `monitoring/`; setup and the alerts are in [docs/ops/monitoring.md](docs/ops/monitoring.md). Hourly jobs on the ops instance also score production's predictions against what happened (delayed accuracy) and measure input drift against the production model's training data; sustained drift starts retraining through `monitor.yml`.

## Docker

The image contains only the serving code and its locked dependencies (CPU-only PyTorch on Linux) and runs as a non-root user. The model isn't baked in: either mount it at `MODEL_PATH` (default `/models/model.pt`) or set `MODEL_URI` to load it from the MLflow registry (below). MLflow's client isn't in the image either; serving fetches the model with two REST calls.

```bash
docker build -t crypto-watch .
docker run --rm -p 8000:8000 -v "$PWD/artifacts/model.pt:/models/model.pt:ro" crypto-watch
python3 scripts/smoke_test.py http://127.0.0.1:8000 --expect-model   # in another terminal
```

CI builds the image on every PR and smoke-tests it with the regression reference model mounted.

## Model regression gate

`model/regression/` holds a frozen 90-day data snapshot, a reference model trained on it, and its expected results. On every PR, the `model-regression` CI job runs that model through the current feature and serving code and fails if:

- test-period macro-F1 drops more than 0.01 below the recorded value, or
- recomputed feature windows or served probabilities differ from the saved ones (train/serve parity).

```bash
uv run python -m model.regression check   # score the reference with the current code
uv run pytest -m regression               # run the gate tests
```

If a change to the features or model is intentional, rebuild the reference in the same PR so the new baseline is reviewed with it:

```bash
uv run python -m model.regression build
```

## API

| Endpoint | Purpose |
|---|---|
| `GET /` | The prediction page: bullish, flat or bearish for the next 6 hours, what each means, the last 48 hours of forecasts next to what happened, and the return of following Crypto Watch since its first production forecast |
| `GET /follow` | The return of following Crypto Watch since its first production forecast: start in cash; then, every 6 hours, buy Bitcoin on bullish, sell on bearish and do nothing on flat, with a 0.1% fee per trade. It's updated hourly on the ops instance ([monitoring.md](docs/ops/monitoring.md#the-pages-if-you-had-followed-crypto-watch-total)). Past results don't predict future ones. `available: false` on staging |
| `GET /predictions?hours=48` | Production's logged forecasts for the last `hours` (up to 336), with the actual outcome where it's known; `available: false` where forecasts aren't logged (staging) |
| `GET /health` | Status, app version, the loaded model's content hash, and live feature freshness. 503 with `status: no_model` when no model is loaded (Docker then marks the container unhealthy); stale features don't change it |
| `POST /predict` | Regime and class probabilities for the latest completed hour (no body), or for a posted window |
| `POST /reload` | Load the model again (e.g. after its alias moved) without restarting; needs `Authorization: Bearer $RELOAD_TOKEN`. A model that fails to load or gives invalid probabilities is rejected (422) and the current one keeps serving. |
| `GET /metrics` | Prometheus metrics, including the served model (`model_info`) and reload results (`model_reloads_total`) |

The service loads its model at startup, from one of:

- **The MLflow registry**, when `MODEL_URI` is set, e.g. `models:/crypto-watch-regime@production`, with `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` (the read-only `reader` account is enough). Downloads are cached by version under `MODEL_CACHE_DIR` (default: a temp folder; mount a volume to keep it across restarts). If MLflow is unreachable, the version the alias pointed to last time is loaded from the cache. `/health` shows it as `model_registry_version` (`crypto-watch-regime/7`).
- **A file**, `$MODEL_PATH` (default `artifacts/model.pt`, created by `model.train`).

Without a model it still starts, and `/predict` returns 503.

**Live predictions.** `POST /predict` with no body uses the latest feature window, which the API keeps in memory and refreshes from Redis every 10 seconds (`$REDIS_URL`, written by the streamer), and returns the regime for the hours after `bar_time`, the newest completed hour used. If Redis becomes unreachable, the window in memory keeps being served until it's stale. It returns 503 with a reason when Redis isn't configured, no window has been read, the newest hour closed more than 75 minutes ago (`$FEATURE_MAX_AGE_MINUTES`), or the features don't match the model. `/health` shows the status under `features` (`fresh`, `stale`, `missing`, `unavailable` or `not_configured`), and how the last read from Redis went (`store`).

**Posted windows.** `/predict` also takes the last `seq_len` hourly feature rows (24 by default), oldest first, each with the raw values of `return_1h, return_6h, volatility_24h, rsi_14, macd, macd_signal, volume_zscore`:

```json
{"features": [[0.001, 0.004, 0.006, 55.2, 0.0012, 0.0009, 0.4], "... 24 rows ..."]}
```

Interactive docs are at `/docs` when the server is running.

## Contributing

This repo follows Gitflow. Every change starts as an issue and lands through a pull request. See [CONTRIBUTING.md](CONTRIBUTING.md).
