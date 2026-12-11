# crypto-watch

Resilient ML model serving with dual-stream CI/CD.

## Course requirements

Where each element the course required is in this repository:

| Requirement | Where | How it's met |
|---|---|---|
| GitHub Actions | [`.github/workflows/`](.github/workflows/) | Nine workflows: CI and CD for code ([`ci-code.yml`](.github/workflows/ci-code.yml), [`cd-code.yml`](.github/workflows/cd-code.yml)), retraining and model delivery ([`ct-model.yml`](.github/workflows/ct-model.yml), [`train.yml`](.github/workflows/train.yml), [`cd-model.yml`](.github/workflows/cd-model.yml)), deployment ([`deploy.yml`](.github/workflows/deploy.yml), [`configure-env.yml`](.github/workflows/configure-env.yml)), the chaos suite ([`chaos.yml`](.github/workflows/chaos.yml)) and drift monitoring ([`monitor.yml`](.github/workflows/monitor.yml)). Each is described under [Workflows](#workflows); the code is mapped under [Repository map](#repository-map). |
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

## Repository map

Every package has its own `tests/` folder; `uv run pytest` runs them all.

**The service and its data**

- [`app/`](app/): the FastAPI service that serves predictions.
  - [`main.py`](app/main.py) is the entry point: the API routes (`/predict`, `/health`, `/reload`, `/predictions`, `/follow`, `/metrics`) and the public page in [`static/index.html`](app/static/index.html).
  - [`registry.py`](app/registry.py) loads the serving model from MLflow by alias; [`models.py`](app/models.py) holds the loaded models and swaps them safely on `/reload`; [`predictor.py`](app/predictor.py) scores feature windows.
  - [`live.py`](app/live.py) reads the latest features from Redis and checks they're fresh.
  - [`shadow.py`](app/shadow.py) runs the shadow test on staging; [`checks.py`](app/checks.py) holds the model pipeline's checks that run on the hosts.
  - [`predictions.py`](app/predictions.py) logs production's predictions; [`follow.py`](app/follow.py) serves the "follow Crypto Watch" total; [`metrics.py`](app/metrics.py) exposes Prometheus metrics; [`schemas.py`](app/schemas.py) defines the request and response models.
- [`streamer/`](streamer/): price data from CoinGecko. [`live.py`](streamer/live.py) polls every 5 minutes and keeps the feature store current; [`archive.py`](streamer/archive.py) and [`raw.py`](streamer/raw.py) keep an append-only raw archive with point-in-time reads; [`backfill.py`](streamer/backfill.py) and [`migrate_raw.py`](streamer/migrate_raw.py) were one-time loads; [`coingecko.py`](streamer/coingecko.py) is the API client.
- [`features/`](features/): raw prices to hourly bars ([`bars.py`](features/bars.py)), technical indicators ([`indicators.py`](features/indicators.py)) and the model's feature table ([`build.py`](features/build.py)).
- [`feature_store/`](feature_store/): the offline store for training, with features as they were known at any time ([`offline.py`](feature_store/offline.py)), and the online store in Redis for serving ([`online.py`](feature_store/online.py), [`materialize.py`](feature_store/materialize.py)).
- [`data/`](data/): DVC pointers to the raw data, which lives in S3 ([Data](#data) below).

**The model**

- [`model/`](model/): training and everything that decides whether a model ships.
  - Training: [`labels.py`](model/labels.py), [`dataset.py`](model/dataset.py) and [`sequences.py`](model/sequences.py) build the dataset; [`lstm.py`](model/lstm.py) is the LSTM and its five-member ensemble; [`train.py`](model/train.py) trains it.
  - Gates: [`evaluate.py`](model/evaluate.py) scores it against the always-flat and persistence baselines; [`tracking.py`](model/tracking.py) logs the run to MLflow and registers models that pass; [`validate.py`](model/validate.py) compares a candidate with production (the KS test) and moves the `staging` alias; [`regression.py`](model/regression.py) and the frozen snapshot in [`regression/`](model/regression/) are CI's model regression gate.
  - Delivery: [`cd.py`](model/cd.py) decides the model pipeline's next step and records results in MLflow; [`promote.py`](model/promote.py) moves the `production` alias or rolls it back.
  - Monitoring: [`drift.py`](model/drift.py) measures input drift, with thresholds from [`drift_thresholds.py`](model/drift_thresholds.py) and the KS gate's noise level from [`ks_noise.py`](model/ks_noise.py); [`accuracy.py`](model/accuracy.py) scores production's predictions once the outcome is known; [`follow.py`](model/follow.py) computes the "follow" total; [`mlflow_probe.py`](model/mlflow_probe.py) checks MLflow is answering.

**Delivery, testing and operations**

- [`.github/workflows/`](.github/workflows/): the nine pipelines ([Workflows](#workflows) below). Issue and PR templates are in [`.github/`](.github/).
- [`Dockerfile`](Dockerfile): the API's container image.
- [`ansible/`](ansible/): [`playbooks/configure_env.yml`](ansible/playbooks/configure_env.yml) configures a host (Docker, Nginx, the model cache, the app's settings) through the [`host` role](ansible/roles/host/); [`playbooks/deploy.yml`](ansible/playbooks/deploy.yml) is the blue/green deploy. Hosts and per-environment settings are in [`inventory/`](ansible/inventory/).
- [`chaos/`](chaos/): the chaos suite. [`run.py`](chaos/run.py) runs the scenarios under load and judges them against the SLOs; [`host.sh`](chaos/host.sh) injects the faults on the staging host; [`k6/load.js`](chaos/k6/load.js) is the load; [`bad_model.py`](chaos/bad_model.py) is the bad-model scenario; [`close_issues.py`](chaos/close_issues.py) closes chaos issues once a run passes.
- [`monitoring/`](monitoring/): Prometheus's config and alert rules ([`prometheus/`](monitoring/prometheus/)), the Grafana dashboard and its generator ([`grafana/`](monitoring/grafana/)), and the measured drift thresholds and KS noise levels (the JSON files).
- [`ops/`](ops/): setup for everything outside the app. systemd units for the ops instance's services and hourly jobs ([`systemd/`](ops/systemd/)); the timers on the CI runner that start the scheduled workflows ([`scheduler/`](ops/scheduler/)); the model pipeline's host scripts ([`cd-model/`](ops/cd-model/)); GPU instance launch ([`gpu/`](ops/gpu/)); setup scripts for the hosts and the CI runner ([`hosts/`](ops/hosts/), [`ci-runner/`](ops/ci-runner/)); IAM policies ([`iam/`](ops/iam/)); the CloudFront origin rule ([`cloudfront/`](ops/cloudfront/)); branch rulesets ([`github/`](ops/github/)); and the MLflow server's environment ([`mlflow/`](ops/mlflow/)).
- [`scripts/`](scripts/): [`ship.sh`](scripts/ship.sh) and [`release.sh`](scripts/release.sh) ship a feature branch and cut a release ([CONTRIBUTING.md](CONTRIBUTING.md)); [`smoke_test.py`](scripts/smoke_test.py) is CI's container smoke test; [`training_summary.py`](scripts/training_summary.py) writes a training run's job summary.

**Documentation**

- [`docs/project_proposal.md`](docs/project_proposal.md) (the design) and [`status_report.md`](status_report.md) (progress and changes).
- [`docs/ops/rebuild.md`](docs/ops/rebuild.md): how to set the whole system up on AWS again, in order.
- [`docs/ops/`](docs/ops/): setup and runbooks, one per part: [AWS](docs/ops/aws.md), [hosts](docs/ops/hosts.md), [Ansible](docs/ops/ansible.md), [deploys](docs/ops/deploy.md), [releases](docs/ops/releases.md), [CI runner](docs/ops/ci-runner.md), [GPU training](docs/ops/gpu.md), [retraining](docs/ops/retraining.md), [MLflow](docs/ops/mlflow.md), [Redis](docs/ops/redis.md), [data archive](docs/ops/archive.md), [monitoring](docs/ops/monitoring.md), [CloudFront](docs/ops/cloudfront.md), [chaos suite](docs/ops/chaos.md) and the [resilience exercises](docs/ops/resilience-exercises.md).
- [CONTRIBUTING.md](CONTRIBUTING.md): branching, PRs and releases.

## Workflows

All are in [`.github/workflows/`](.github/workflows/). The scheduled ones are started by systemd timers on the CI runner ([`ops/scheduler/`](ops/scheduler/)) through GitHub's API, so GitHub lists them as "Manually triggered".

| Workflow | Runs when | What it does | Docs |
|---|---|---|---|
| [`ci-code.yml`](.github/workflows/ci-code.yml) | Every PR into `develop`; called by `cd-code.yml` | Code CI: `lint` (Ruff), `test` (pytest, 80% coverage), `model-regression`, `docker` (build and smoke test the image) and `data` (the DVC data is in S3). These are `develop`'s required checks. | [CONTRIBUTING.md](CONTRIBUTING.md) |
| [`cd-code.yml`](.github/workflows/cd-code.yml) | Push to `release/**`, `hotfix/**` or `main` | Code delivery. On a release branch: CI, build the image once, deploy to staging, chaos gate, then merge into `main`. On `main`: deploy that same image to production, tag the release and back-merge into `develop`. | [releases.md](docs/ops/releases.md) |
| [`deploy.yml`](.github/workflows/deploy.yml) | Called by `cd-code.yml`; by hand, including rollbacks | Blue/green deploy of an image to staging or production with Ansible. | [deploy.md](docs/ops/deploy.md) |
| [`configure-env.yml`](.github/workflows/configure-env.yml) | By hand | Configures the staging or production host with Ansible. | [ansible.md](docs/ops/ansible.md) |
| [`chaos.yml`](.github/workflows/chaos.yml) | Called by `cd-code.yml` for every release; weekly, Sundays 08:17 UTC; by hand | The chaos suite against staging: nine scenarios for a release, all twelve weekly. A failure opens an issue; a later pass closes it. | [chaos.md](docs/ops/chaos.md) |
| [`ct-model.yml`](.github/workflows/ct-model.yml) | Daily, 07:23 UTC; on `drift-detected` from `monitor.yml` | Continuous training: train, evaluate against the baselines, register, validate against production, and move the `staging` alias. | [retraining.md](docs/ops/retraining.md) |
| [`train.yml`](.github/workflows/train.yml) | Called by `ct-model.yml`; by hand | Trains the model on an on-demand GPU instance (or the CI runner) and logs the run to MLflow. | [gpu.md](docs/ops/gpu.md) |
| [`cd-model.yml`](.github/workflows/cd-model.yml) | After `ct-model.yml`; hourly at :41 | Model delivery: reload staging with the candidate, run the shadow test for at least 24 hours, promote to production with a health check, or roll back. | [retraining.md](docs/ops/retraining.md) |
| [`monitor.yml`](.github/workflows/monitor.yml) | Hourly at :52 | Starts retraining when Prometheus's input-drift alert is firing and no training run started in the last 24 hours. | [monitoring.md](docs/ops/monitoring.md) |

## Status

Complete. Built in fall 2026 as the course project for CSC 519 (DevOps) at NC State, and ran in production on AWS until December 2026, shipping 16 releases (see the tags). The AWS infrastructure has since been shut down; [docs/ops/rebuild.md](docs/ops/rebuild.md) gives the order to bring it back, and each runbook in [docs/ops/](docs/ops/) has the commands. See the [project proposal](docs/project_proposal.md) for the full design and the [status report](status_report.md) for how it went.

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
