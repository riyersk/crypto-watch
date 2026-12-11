# Crypto Watch

**Production ML serving with dual-stream CI/CD.** A PyTorch model forecasts Bitcoin's market regime (bullish, bearish or flat over the next six hours) from a live price stream. The code and the model ship on two independent, fully automated pipelines, each with its own gates, and every code release has to survive a chaos-engineering suite on staging before it can reach production.

It ran on AWS from October to December 2026 and shipped 16 releases through the pipeline (see the tags). The infrastructure has since been shut down; [docs/ops/rebuild.md](docs/ops/rebuild.md) brings it back.

![The two pipelines: code on the left, models on the right, meeting in one running service](docs/pipeline.png)

## Why it's built this way

Code and models change for different reasons and at different rates. A bug fix shouldn't wait for a retrain, and a retrained model shouldn't need a redeploy. So each has its own pipeline and its own definition of "safe to ship", and they meet in one running service that can swap its model in place.

## Highlights

- **Two pipelines, one service.** Code goes from a pull request through CI, a release branch, a blue/green deploy to staging, the chaos gate and an automatic merge into `main`, which deploys the exact image that passed staging to production. Models are retrained daily on an on-demand GPU and must beat two baselines, pass a statistical comparison with production and a shadow test on live data, then are hot-swapped into production without a restart, with an automatic rollback if production doesn't report the new version within 30 seconds.
- **A chaos-engineering release gate.** Nine fault scenarios run against staging under steady load on every release: a killed container, CPU saturation, running out of memory, a corrupted model file, the model registry and the feature store becoming unreachable, a slow and lossy network, a full disk, and a deliberately broken release. Each is judged against SLOs: at least 99.5% of requests succeed, p99 latency under 200 ms, no client-visible outage over 10 seconds, recovery within 30 seconds. A failure blocks the release and opens an issue; the next passing run closes it. Three heavier scenarios (a host reboot, the breaking point under load, a useless model) run weekly. The suite drove real design changes, such as serving from memory through a feature-store outage.
- **Gates calibrated from data, not guessed.** The statistical gate's thresholds come from measuring how much equivalently trained models disagree with each other, which also informed serving a five-model ensemble. Input-drift thresholds come from how much each feature's week normally moves.
- **Reproducible by construction.** Every price observation is kept with the time it was received, so any training set or past serving window can be rebuilt exactly as it was known then. Parity tests check that serving computes the same features as training, and a frozen reference model on a frozen data snapshot is a regression gate in CI.
- **Operated, not just deployed.** Prometheus and Grafana track latency, errors, data freshness, input drift and the model's accuracy once outcomes are known, with alerts; drift can start a retrain. Documented resilience exercises cover losing the GPU mid-training and losing the shared ops instance.
- **No long-lived credentials.** AWS access is through instance roles, GitHub secrets are scoped to environments, and the only GitHub token kept on a server can do nothing but start workflows.
- **Engineering hygiene.** Over 400 tests with an 80% coverage gate, Ruff, Gitflow with branch protection, one-command shipping and release scripts, and a runbook for every piece of infrastructure.

## How it works

**Data and features.** A streamer polls CoinGecko every 5 minutes into an append-only raw archive in S3, filling any gap after an outage on its own. One feature code path serves both sides: the offline store builds training sets as of any past time, and the online store (Redis) holds the latest window for serving.

**Model.** An LSTM ensemble over 24 hours of seven indicators (returns, volatility, RSI, MACD, volume) classifies the next six hours as bullish, bearish or flat. It's judged on macro-F1 against always predicting "flat" and against repeating the last six hours' regime.

**Serving.** FastAPI in Docker, behind Nginx, on one small instance per environment, two containers each (blue and green). The model comes from the MLflow registry by alias (`@staging`, `@production`) and is cached, so serving survives a registry outage. The public page and API went through CloudFront with WAF rate limiting.

**Code stream** (`ci-code.yml`, `cd-code.yml`): lint, tests, the model regression gate, a container smoke test and a data check on every PR; a `release/*` branch then builds the image once, deploys it blue/green to staging with Ansible, runs the chaos gate, merges to `main`, deploys the same image to production, tags the release and merges back into `develop`.

**Model stream** (`ct-model.yml`, `train.yml`, `cd-model.yml`): train on a GPU instance that exists only for that job, evaluate against the baselines, register in MLflow, compare with production, move the `staging` alias, shadow-test against production on live data, then promote with a health check and automatic rollback. Every gate's result is recorded on the model version in MLflow, with the exact data it was trained on.

## Design decisions

- **Blue/green for code, shadow testing for models.** Blue/green gives an instant switch and an instant rollback on a single host per environment, with the new container checked before it takes traffic. A new model's risk is different (its predictions, not its code), so it's tried on live data in a shadow test before it serves anyone.
- **A self-hosted runner in the VPC.** Deploys, chaos tests and the model pipeline need the private network; one runner there keeps every host closed to the internet.
- **CloudFront's free plan instead of a load balancer.** HTTPS, WAF and rate limiting for $0 instead of about $30 a month, with production reachable only from CloudFront's addresses.
- **GPU on demand.** A GPU instance registers itself as a one-job runner, trains, and terminates, with a hard time cap, so it costs cents a run instead of hundreds a month.

## Stack

PyTorch · FastAPI · MLflow · Redis · Docker / GHCR · Nginx · Ansible · GitHub Actions (self-hosted runner, on-demand GPU runners) · AWS (EC2, S3, IAM, CloudFront, WAF) · Prometheus · Grafana · k6 · DVC · uv · pytest · Ruff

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
- [`data/`](data/): DVC pointers to the raw data, which lived in S3.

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

## Running it locally

Requires [uv](https://docs.astral.sh/uv/), which installs Python 3.12 if needed.

```bash
uv sync                                   # dependencies into .venv
uv run pytest                             # tests (CI requires 80% coverage)
uv run ruff check && uv run ruff format --check
uv run python -m model.regression check   # the model regression gate, on the committed snapshot
```

To serve the committed reference model in Docker and smoke-test it:

```bash
docker build -t crypto-watch .
docker run --rm -p 8000:8000 -v "$PWD/model/regression/reference.pt:/models/model.pt:ro" crypto-watch
python3 scripts/smoke_test.py http://127.0.0.1:8000 --expect-model   # in another terminal; docs at /docs
```

Training needs price data: put a free CoinGecko Demo API key in `.env` (copy `.env.example`), fetch 90 days with `uv run --env-file .env python -m streamer.backfill`, then `uv run python -m model.train` trains, compares with the baselines and saves to `artifacts/`. `--as-of <time>` trains on only what was known by then.

## Running it on AWS

[docs/ops/rebuild.md](docs/ops/rebuild.md) gives the order, the cost (about $120 a month) and the values to change; each runbook in [docs/ops/](docs/ops/) has the exact commands.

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

## Background

Built in fall 2026 as the course project for CSC 519 (DevOps) at NC State. The [project proposal](docs/project_proposal.md) has the original design and plan, and the [status report](status_report.md) the progress and the changes along the way.

<details>
<summary>Where each course requirement is met</summary>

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

</details>
