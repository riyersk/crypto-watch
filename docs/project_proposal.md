# Project Proposal: Resilient ML Model Serving with Dual-Stream CI/CD

## 1. Overview

This project builds an end-to-end **MLOps + DevOps platform** for serving a PyTorch LSTM model that classifies cryptocurrency market regimes (**bullish / bearish / flat**) from a continuously updating CoinGecko price stream.

The central design principle is **dual-stream deployment**: code changes and model changes are versioned, tested, and released on independent schedules through separate, fully automated pipelines. Each stream has its own gates in a shared staging environment, and the two converge in production, where a new model is hot-swapped into the already-running service without redeploying the container.

The **DevOps depth area** is **resilience engineering for ML inference**: a chaos and stress testing suite that runs as a release gate on every code release, targeting 6 ML-specific failure modes with defined SLOs the system must hold under fault conditions.

### Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| Framework | FastAPI + Uvicorn |
| ML | PyTorch LSTM, MLflow (tracking + registry) |
| Feature Store | Feast: SQLite/Parquet offline store, Redis online store (shared by staging and production) |
| Data | CoinGecko Demo API, DVC |
| Container | Docker, GHCR |
| IaC / Config | Ansible |
| CI/CD | GitHub Actions (5 workflows) |
| GPU Training | CML (on-demand cloud GPU runner) |
| Monitoring | Prometheus, Grafana (dashboard + drift and accuracy alerting) |
| Chaos / Load | k6, stress-ng, custom chaos scripts |
| Branching | Git (main / develop / release/*) |

---

## 2. Requirements Mapping

| # | Requirement | Where It Is Met |
|---|---|---|
| 1 | **GitHub Actions** | Five workflows: `ci-code.yml`, `cd-code.yml`, `ct-model.yml`, `cd-model.yml`, `chaos.yml` |
| 2 | **Linting step** | `ci-code.yml` → `ruff check` + `ruff format --check` on every PR to `develop` |
| 3 | **Testing step** | `ci-code.yml` → `pytest` with 80% coverage gate + model regression gate (current production model run through the new code's inference path; macro-F1 ≥ 0.70 and train/serve parity) |
| 4 | **Secret management through GitHub** | GitHub Environments (`staging`, `production`) with scoped secrets: SSH keys, host addresses, `/reload` auth token. Repository secrets: MLflow URI, CoinGecko API key, CML cloud credentials, release-bot token. No secrets in code or repo. |
| 5 | **Ansible playbook to configure staging/test environment** | `ansible/playbooks/configure_env.yml` run against `inventory/staging.ini`: installs Docker + Nginx, writes app env config, deploys the blue/green Nginx upstream. The same playbook configures production from `inventory/production.ini`. |
| 6 | **Branch protection rules** | `develop` (default branch): require PR, require `lint` + `test` checks, merge commits only (squash disabled to keep incremental history). `main`: require PR, require `staging-deploy` + `chaos-suite` checks, merges restricted to the release bot. Required approvals set to 0 because GitHub doesn't allow approving your own PR on a single-developer project; required checks enforce the gates instead. |
| 7 | **Release branch trigger** | `cd-code.yml` triggers on `push: branches: ['release/*', 'hotfix/*']`. Every push to a release or hotfix branch, including fixes made during staging, rebuilds and reruns the full staging gates. |
| 8 | **Deployment strategy** | **Code:** blue/green via Ansible (new container on the idle slot, health check, Nginx switches upstream, old slot kept for instant rollback). **Model:** gated alias promotion + runtime hot-swap via `/reload` (offline KS test → staging health check + shadow test → move `production` alias → `/reload`). |
| 9 | **Deployment in a container** | FastAPI app in a slim Docker image, pushed to GHCR, deployed via the `community.docker.docker_container` Ansible module. The model is loaded at runtime from the MLflow Registry, not baked into the image. |
| 10 | **ML / AI component** | PyTorch LSTM regime classifier trained on streaming crypto data, versioned in the MLflow Registry, retrained continuously via `ct-model.yml` |
| 11 | **GPU training** | `ct-model.yml` runs on a CML-managed cloud GPU runner (AWS g4dn.xlarge). `nvidia-smi` and `torch.cuda.is_available()` verification step in the workflow. |
| 12 | **Feature store** | Feast: offline store (training via `get_historical_features`) + Redis online store (serving via `get_online_features`). The streamer writes new rows to both through a Feast push source. Feature views versioned in Git; `feast apply` in CI. |
| 13 | **DevOps depth: chaos & resilience testing** | `chaos.yml` (called by `cd-code.yml` on every release, plus a weekly run) + `chaos/` directory: 6 fault-injection scenarios, k6 load test, SLO verification (p99 < 200ms, availability > 99.5%, failover < 10s, model swap < 30s) |
| 14 | **Robust runtime monitoring** | Prometheus + Grafana: latency p50/p99, request rate, live model version, feature freshness, input-drift KS stat, delayed accuracy on resolved predictions. Drift alert triggers retraining automatically. |

---

## 3. Architecture

### Figure 1: Pipeline Overview

![Dual-stream pipeline](pipeline.png)

The code stream (left) and model stream (right) each pass through their own gates in staging before reaching production. Any failed gate stops that release (red) without affecting the other stream or the live system. A drift alert from production monitoring feeds back into the retrain trigger, closing the loop.

### Figure 2: System Components

```mermaid
graph TB
    subgraph SHARED["Shared Services"]
        CG["CoinGecko Demo API"]
        STREAM["Streamer<br/>poll every 5 min"]
        OFF["Feast Offline Store<br/>SQLite + Parquet"]
        ON["Feast Online Store<br/>Redis"]
        REG["MLflow Tracking + Registry<br/>aliases: staging, production"]
        PROM["Prometheus"]
        GRAF["Grafana<br/>dashboards + alerts"]
    end

    subgraph STG["Staging Host"]
        S_NGINX["Nginx<br/>blue/green upstream"]
        S_API["FastAPI service<br/>champion + challenger"]
    end

    subgraph PRD["Production Host"]
        P_NGINX["Nginx<br/>blue/green upstream"]
        P_API["FastAPI service<br/>/predict /health /metrics /reload"]
    end

    CG --> STREAM
    STREAM -->|push| OFF
    STREAM -->|push| ON
    ON --> S_API
    ON --> P_API
    REG --> S_API
    REG --> P_API
    S_NGINX --> S_API
    P_NGINX --> P_API
    S_API --> PROM
    P_API --> PROM
    PROM --> GRAF
    GRAF -->|drift alert| GH["GitHub repository_dispatch<br/>→ ct-model.yml"]
```

Staging and production run the same image and the same Ansible roles. The shared services can be a third VM or a separate Docker network on one VM; the Ansible inventory decides.

### Dual-Stream Deployment

```
CODE CHANGES (Git)                 MODEL CHANGES (Registry)
──────────────────                 ────────────────────────
• Feature branch → PR → CI         • Retrain: cron / drift alert / manual
• Merge to develop                 • Build training set (Feast offline)
• Cut release/v1.x.y               • GPU train → evaluation gate
• Docker build → GHCR              • Register, set "staging" alias
• Deploy to staging                • Offline KS test vs. production model
• Health check + chaos suite       • Load in staging: health check + shadow test
  (fixes pushed to release branch) • Move "production" alias
• Merge release → main             • /reload hot-swap (no redeploy)
• Promote same image to prod
• Tag v1.x.y on main
• Back-merge release → develop

     ↓ both converge in one running system ↓

  RUNNING SYSTEM = Docker image (code) + "production" model alias
  Image tag:   ghcr.io/<org>/ml-serving:v1.3.0
  Model alias: models:/crypto-regime-lstm@production → v7
```

---

## 4. Release Flow in Detail

### 4.1 Code Stream

The code stream follows standard **Gitflow** (branch rules in `CONTRIBUTING.md`).

1. **CI (PR to `develop`):** ruff, pytest with 80% coverage, and the model regression gate, which runs the current production model through the new code's preprocessing and inference path to catch code changes that silently break predictions.
2. **Cut release:** create `release/v1.x.y` from `develop`.
3. **Build:** every push to the release branch triggers `cd-code.yml`, which reruns lint and tests, builds the image, and pushes it to GHCR.
4. **Staging:** Ansible deploys the image to staging using the same blue/green `deploy.yml` used in production, so the cutover itself is rehearsed. Then:
   - **Health check:** container up, `/health` returns 200, Redis and MLflow reachable, current production model loads, one end-to-end prediction succeeds through Nginx.
   - **Chaos suite:** `chaos.yml` runs all 6 scenarios under k6 load and verifies SLOs.

   If either fails, the fix is committed to the release branch, and the push reruns steps 3–4. Nothing reaches `main` without passing the gates on its final commit.
5. **Merge release → main:** on pass, the release bot opens a PR to `main` and enables auto-merge. The required checks (`staging-deploy`, `chaos-suite`) are the staging results above.
6. **Production:** the push to `main` deploys the **same image digest** that passed staging (no rebuild) via blue/green, and the workflow tags `v1.x.y` on `main`. The new container loads whatever model the `production` alias points to at startup.
7. **Back-merge:** the bot immediately opens a PR merging the release branch into `develop`, so fixes made during staging aren't lost from the next release.

**Hotfixes:** for an urgent production bug, the immediate response is a blue/green rollback to the previous slot. The fix then goes on `hotfix/v1.x.y+1`, branched from `main`, and follows steps 3–7 exactly like a release, including the chaos suite. Hotfixes never skip staging.

### 4.2 Model Stream

1. **Retrain trigger:** daily cron, a drift alert from Grafana (via `repository_dispatch`), or manual dispatch.
2. **Build training set:** `get_historical_features` from the Feast offline store. Training never reads from the online store.
3. **GPU train** on the CML runner; parameters, metrics, artifacts, and feature lineage logged to MLflow.
4. **Model evaluation gate:** macro-F1 ≥ 0.70 on a held-out time-ordered test set.
5. **Register** the model and point the `staging` alias at it.
6. **Offline KS test vs. production model:** both models predict on the most recent 14 days of held-out data, and a two-sample KS test compares their predicted class-probability distributions, one test per class. Pass if the KS statistic D < 0.1 for every class. This guards against degenerate models (for example, one that collapses to a single class) without requiring the two models to agree. On the first-ever deployment there is no production model, so this step is skipped.
7. **Staging (`cd-model.yml`):** the staging service loads the challenger (`staging` alias) alongside the champion (`production` alias).
   - **Model health check:** loads from the registry, input schema matches the Feast feature view, train/serve parity on a saved input set, valid outputs (no NaN, probabilities sum to 1), latency and memory within limits, `/reload` works, and the model runs on the code version currently in production.
   - **Shadow test:** every time new features arrive, the staging service scores both models on the same live features and logs both predictions. No traffic is served. After a 24-hour window (288 paired predictions), it passes if there were no errors, p99 latency is within SLO, no class exceeds 90% of predictions, and the per-class KS statistic D < 0.2 versus the champion. The threshold is looser than offline because the sample is smaller.
8. **Promote:** move the `production` alias to the new version, `POST /reload` on the live production slot, and confirm `/health` reports the new version within 30 seconds. If it doesn't, the alias is moved back and `/reload` is called again (automatic rollback).

The shadow window is longer than a GitHub-hosted job can run (6 hours), so `cd-model.yml` is split: one run deploys to staging and starts the shadow test, and an hourly scheduled run evaluates any shadow test whose window has finished and promotes or blocks.

### 4.3 Monitoring and the Feedback Loop

- **Latency, request rate, errors:** standard FastAPI metrics.
- **Live model version and image tag:** exposed on `/health` and `/metrics` for full lineage.
- **Feature freshness:** age of the newest row in Redis; alert if older than 15 minutes.
- **Input drift:** KS statistic of each live feature (last 24h) versus its training distribution. If any feature exceeds 0.2 for 1 hour, Grafana fires a webhook that dispatches `ct-model.yml`.
- **Delayed accuracy:** a prediction's true regime is only known once its 6-hour horizon has passed. Accuracy is therefore computed on resolved predictions from one horizon ago, as a rolling 24-hour value. Alert if it drops below 0.65.

**Regime label definition** (tunable): bullish if the next 6-hour return is above +1%, bearish if below −1%, otherwise flat.

### 4.4 Development Process

Even as a single-developer project, all work follows the same GitHub process a team would:

- **Issues for every feature**, created from templates with acceptance criteria and assigned to the developer. The 4-week plan below maps to the issue backlog, tracked on a GitHub Project board.
- **Feature branches from `develop`**, named `feature/<issue#>-<short-name>`.
- **Small, incremental commits** using Conventional Commit messages (`feat:`, `fix:`, `test:`, `ci:`, `docs:`).
- **PRs for every merge**, linked to their issue with `Closes #<issue#>`. Squash merging is disabled so the commit history is preserved.
- **Release and hotfix branches** as described in 4.1, with automated back-merges into `develop`.

---

## 5. Chaos & Resilience Suite (DevOps Depth)

All scenarios run against **staging only**. Nothing touches the shared services, so a chaos run can never degrade production's features or registry.

| # | Scenario | What It Proves | Tool |
|---|---|---|---|
| 1 | Kill live container mid-request | Nginx retries on the standby slot (`proxy_next_upstream`); no 5xx returned; container restarts | `docker kill` |
| 2 | Corrupt model artifact | `/reload` rejects the bad model and keeps serving the current one | Custom script (overwrite cached `.pt` file) |
| 3 | Registry partition (staging cut off from MLflow) | Service falls back to its locally cached model and doesn't crash; `/health` reports staleness | `iptables` DROP rule on staging host |
| 4 | Feature store partition (staging cut off from Redis) | Service serves last-known features flagged as stale; freshness alert fires; returns 503 after a cutoff instead of predicting on very old data | `iptables` DROP rule on staging host |
| 5 | CPU saturation + load | p99 stays under SLO; requests queue rather than drop | `stress-ng` + `k6` |
| 6 | OOM the container | OOMKilled → restart → model reloads → serving again in < 30s | Docker `--memory` limit |

### SLOs

```yaml
objectives:
  availability: 99.5%        # < 21.6 min downtime / month
  latency_p99: 200ms         # Inference response time
  model_swap_time: 30s       # /reload completes within 30s
  failover_time: 10s         # Traffic served by standby slot within 10s
```

---

## 6. Repo Structure

```
ml-model-serving/
├── app/                          # ← SERVING CODE (versioned by Git)
│   ├── main.py                   #    FastAPI app: /predict /health /metrics /reload
│   ├── model_loader.py           #    Loads model by alias, local cache fallback, champion/challenger
│   ├── shadow.py                 #    Staging-only: scores both models, logs paired predictions
│   ├── schemas.py
│   └── tests/
│       ├── test_api.py
│       ├── test_model.py
│       └── test_parity.py        #    Train/serve parity on saved inputs
├── model/                        # ← TRAINING CODE (versioned by Git)
│   ├── lstm.py                   #    PyTorch LSTM definition
│   ├── train.py                  #    Builds training set from Feast, trains on GPU, logs to MLflow
│   ├── evaluate.py               #    Evaluation gate (macro-F1)
│   ├── ks_offline.py             #    Offline KS test vs. production model
│   ├── register.py               #    Register + alias management
│   └── config.yaml               #    Hyperparameters, label horizon/thresholds
├── streamer/                     # ← DATA INGESTION
│   ├── poll.py                   #    CoinGecko poll every 5 min → Feast push source
│   └── backfill.py               #    One-time 90-day hourly backfill
├── feast/                        # ← FEATURE STORE (versioned by Git)
│   ├── feature_store.yaml        #    Offline (SQLite/Parquet) + online (Redis)
│   ├── crypto_features.py        #    Feature views + push source
│   └── feature_service.py        #    Named feature set used by train and serve
├── data/                         # ← DATA (versioned by DVC)
├── scripts/
│   ├── shadow_test.py            #    Evaluates a finished shadow window → pass/fail
│   └── promote.py                #    Move production alias, /reload, verify, auto-rollback
├── Dockerfile
├── docker-compose.yml            #    Local dev
├── ansible/                      # ← INFRA (versioned by Git)
│   ├── inventory/
│   │   ├── shared.ini
│   │   ├── staging.ini
│   │   └── production.ini
│   ├── playbooks/
│   │   ├── configure_shared.yml  #    Redis, MLflow, streamer, Prometheus, Grafana
│   │   ├── configure_env.yml     #    Docker, Nginx, app env (staging or production)
│   │   └── deploy.yml            #    Blue/green deploy
│   └── roles/
│       └── ml-serving/
│           ├── tasks/main.yml
│           └── templates/
│               ├── nginx.conf.j2
│               └── app.env.j2
├── chaos/                        # ← CHAOS / RESILIENCE
│   ├── experiments/
│   │   ├── kill_container.sh
│   │   ├── corrupt_model.sh
│   │   ├── registry_partition.sh
│   │   ├── feature_store_partition.sh
│   │   ├── cpu_saturation.sh
│   │   └── oom_container.sh
│   ├── load/
│   │   └── k6_inference.js
│   └── slo/
│       ├── slo.yaml
│       └── check_slo.py
├── monitoring/
│   ├── prometheus.yml
│   └── grafana/                  #    Dashboard JSON + alert rules
├── docs/
│   ├── pipeline.svg              #    Figure 1 source
│   └── pipeline.png
├── .github/
│   └── workflows/
│       ├── ci-code.yml
│       ├── cd-code.yml
│       ├── ct-model.yml
│       ├── cd-model.yml
│       └── chaos.yml
├── .cml.yaml
├── dvc.yaml
├── requirements.txt
└── Makefile
```

---

## 7. Plan (4 Weeks, AI-Accelerated)

### Week 1 — App + CI + Container

| Day | Task | Deliverable |
|---|---|---|
| 1 | Repo setup (Gitflow branches, templates, issue backlog, project board, branch protection), FastAPI app (`/predict`, `/health`, `/metrics`), Dockerfile | Working app |
| 2 | 90-day backfill, label definition, PyTorch LSTM (CPU for now), unit tests | Model + tests |
| 3 | `ci-code.yml` (ruff + pytest + coverage gate), green on a PR | CI passing |
| 4 | Model regression gate + parity test in CI, Codecov, 2–3 demo PRs (one passing, one failing) | Gate evidence |
| 5 | Buffer: CI flakes, lint fixes, verify container runs standalone | Stable CI |

**Exit criteria:** PR → lint + test + regression gate all run → merge → `docker build` + `docker run` works locally.

### Week 2 — Feast + Streamer + MLflow + GPU Training

| Day | Task | Deliverable |
|---|---|---|
| 1 | Feast: feature views, push source, `feast apply`, verify `get_historical_features` | Offline store working |
| 2 | Streamer pushing to offline + Redis online store; verify `get_online_features` from FastAPI | Live features |
| 3 | MLflow server; `train.py` logs experiments, registers model, sets `staging` alias | MLflow integrated |
| 4 | CML: `.cml.yaml`, verify CUDA in workflow, first GPU training run | GPU training |
| 5 | `ct-model.yml` end to end: training set → GPU train → evaluation gate → register → offline KS test | Retrain pipeline |

**Exit criteria:** `ct-model.yml` runs on GPU, produces a registered model with the `staging` alias, and the evaluation gate and offline KS test each block a deliberately bad model.

### Week 3 — CD + Ansible + Blue/Green + Shadow

| Day | Task | Deliverable |
|---|---|---|
| 1 | Ansible: `configure_shared.yml` + `configure_env.yml` for staging and production | Hosts provisioned |
| 2 | Ansible: `deploy.yml` blue/green (prove it first with a static-page container) | Deploy playbook |
| 3 | `cd-code.yml`: release/hotfix push → build → staging deploy → health check → auto-merge PR → production deploy of same digest → tag → back-merge PR | Code CD working |
| 4 | `cd-model.yml`: staging load + model health check + shadow logging; `model_loader.py` with cache + champion/challenger | Model staging working |
| 5 | Shadow evaluation (hourly schedule) + `promote.py` with auto-rollback. Buffer. | Model CD working |

**Exit criteria:** Cut `release/v1.0.0` → staging → production with no manual steps. Retrain → shadow test → automatic promotion → `/reload` → new model serving.

### Week 4 — Chaos + Monitoring + Demo + Report

| Day | Task | Deliverable |
|---|---|---|
| 1 | Prometheus + Grafana via Ansible: dashboard, freshness, drift KS stat, delayed accuracy, alert rules, drift webhook → `ct-model.yml` | Monitoring + feedback loop |
| 2 | k6 load script + chaos scenarios 1, 5, 6 | 3 scenarios working |
| 3 | Chaos scenarios 2, 3, 4 + SLO checker + `chaos.yml` wired into `cd-code.yml` | All 6 scenarios gating releases |
| 4 | Full run, fix failures, tune limits. Record 10-min demo. | Chaos report + video |
| 5 | README, report (overview, requirements table, depth discussion, lessons learned), screenshots | Final deliverables |

**Exit criteria:** 10-min video showing the full dual-stream story: code release through staging gates to production → retrain → shadow test → hot-swap → injected drift triggers retraining → a chaos failure blocks a bad release.

---

## 8. Risk & Mitigation

| Risk | Mitigation |
|---|---|
| CoinGecko Demo limits (100 calls/min, 10,000 calls/month) | Poll one coin every 5 min (~8,640 calls/month). History comes from a one-time hourly backfill, not repeated polling. |
| 24-hour shadow window too long for the demo | Window length is a config value; use a short window in the demo and say so, noting the reduced statistical power |
| Shadow test exceeds GitHub job time limit | Split `cd-model.yml`: start shadow on deploy, evaluate on an hourly schedule |
| Back-merge conflicts between release and `develop` | Keep releases small and short-lived; the bot opens the back-merge PR immediately after the release merges, so `develop` has little time to diverge |
| Release bot auto-merge permissions | Use a GitHub App token scoped to this repo; branch ruleset allows only the bot to merge into `main` |
| Grafana webhook can't call `repository_dispatch` directly | Fallback: a small relay endpoint that reformats the alert and forwards it with the token |
| Shared services are a single point of failure | Out of scope to make HA; chaos never targets them; documented in report |
| MLflow server setup complexity | Single `mlflow server` on the shared host, SQLite backend + local artifact store |
| Ansible + Docker module instability | Pin `ansible-core==2.18` and `community.docker==3.10`; test with `--check` first |
| CML GPU runner not connecting | Budget 2–3 hours; fallback: self-hosted runner on a local GPU |
| Feast + MLflow version incompatibility | Pin versions early, test locally before CI |
| Blue/green Nginx upstream not switching | Have it working with a static-page container by Week 3 Day 2. Fallback: rolling restart. |
| Registry partition scenario complexity | Requires local model cache in `model_loader.py`. If not working by Week 4 Day 3, document as "designed but not yet verified." |
| Scope creep | Explicit out-of-scope list below. AI helps with boilerplate but not integration debugging. |

---

## 9. Out of Scope (Documented for Report)

- Kubernetes / Helm (Ansible + Docker is sufficient)
- Kafka or other streaming ingestion (the streamer pushes directly through a Feast push source)
- Live-traffic A/B testing (one coin, low traffic; shadow testing gives the same signal without user impact)
- High availability for shared services (Redis, MLflow, Prometheus)
- Dedicated Feast feature server container (in-process SDK instead)
- Multi-model ensemble
- Production-grade observability (OpenTelemetry, distributed tracing)
- Terraform (Ansible covers infrastructure needs)

These are noted as future extensions to show awareness without expanding scope.

---

## 10. Deliverable Checklist

- [ ] 5 GitHub Actions workflows (`ci-code`, `cd-code`, `ct-model`, `cd-model`, `chaos`)
- [ ] Branch protection rules (screenshots for report)
- [ ] Development follows Gitflow: issue per feature, feature branch + PR per issue, release branches
- [ ] Ansible playbooks (shared services, environment config, blue/green deploy)
- [ ] MLflow tracking + registry (3+ model versions with feature lineage, alias history)
- [ ] Feast feature store (offline + online, push source, `feast apply` in CI)
- [ ] GPU training via CML (cloud, ~$1 total cost)
- [ ] Offline KS test + staging shadow test with automatic promotion and rollback
- [ ] Grafana dashboard (latency, model version, feature freshness, drift KS stat, delayed accuracy, alerts) + drift-triggered retraining
- [ ] 6 chaos scenarios + k6 load test + SLO verification, gating every release
- [ ] Recorded demo (10 min continuous)
- [ ] README with architecture diagram and "how to reproduce"
- [ ] Final report: overview, requirements table, depth discussion, lessons learned

---

## 11. Workflow Diagrams

### Figure 3: CI-Code (PR to develop)

```mermaid
graph LR
    PR["Pull Request<br/>to develop"] --> LINT
    LINT["ruff check<br/>ruff format --check"] -->|pass| TEST
    LINT -->|fail| FAIL1["❌ PR blocked"]
    TEST["pytest<br/>coverage ≥ 80%"] -->|pass| GATE
    TEST -->|fail| FAIL2["❌ PR blocked"]
    GATE["Model regression gate<br/>production model, new code<br/>macro-F1 ≥ 0.70 + parity"] -->|pass| MERGE["✅ Merge allowed"]
    GATE -->|fail| FAIL3["❌ PR blocked"]

    style FAIL1 fill:#fdd,stroke:#c00
    style FAIL2 fill:#fdd,stroke:#c00
    style FAIL3 fill:#fdd,stroke:#c00
    style MERGE fill:#dfd,stroke:#0a0
```

### Figure 4: CD-Code (release/* or hotfix/* push, then main push)

```mermaid
graph TB
    PUSH["Push to release/v1.x.y<br/>or hotfix/v1.x.y"] --> CI["Lint + tests"]
    CI --> BUILD["Docker build<br/>push to GHCR"]
    BUILD --> SDEPLOY["Ansible deploy.yml<br/>staging, blue/green"]
    SDEPLOY --> HEALTH["Health check"]
    HEALTH -->|fail| B1["❌ Blocked<br/>fix on branch, push again"]
    HEALTH -->|pass| CHAOS["chaos.yml<br/>6 scenarios + k6 + SLOs"]
    CHAOS -->|fail| B2["❌ Blocked<br/>fix on branch, push again"]
    CHAOS -->|pass| PRMAIN["Bot opens PR → main<br/>auto-merge on required checks"]
    PRMAIN --> MAIN["Push to main"]
    MAIN --> PDEPLOY["Ansible deploy.yml<br/>production, same image digest"]
    PDEPLOY --> PHEALTH["Health check on idle slot"]
    PHEALTH -->|fail| PRB["Keep current slot<br/>stop new container"]
    PHEALTH -->|pass| SWITCH["Nginx switches upstream"]
    SWITCH --> TAG["Tag v1.x.y on main"]
    TAG --> BACK["✅ Bot opens back-merge PR<br/>→ develop"]

    style B1 fill:#fdd,stroke:#c00
    style B2 fill:#fdd,stroke:#c00
    style PRB fill:#fdd,stroke:#c00
    style BACK fill:#dfd,stroke:#0a0
```

### Figure 5: CT-Model (cron / drift alert / manual)

```mermaid
graph TB
    TRIGGER["cron 0 2 * * *<br/>OR repository_dispatch: drift<br/>OR workflow_dispatch"] --> CML["CML: launch GPU runner"]
    CML --> VERIFY["nvidia-smi<br/>torch.cuda.is_available"]
    VERIFY --> TSET["Feast get_historical_features<br/>build training set"]
    TSET --> TRAIN["PyTorch LSTM training<br/>device=cuda"]
    TRAIN --> LOG["MLflow: params, metrics,<br/>artifacts, feature lineage"]
    LOG --> EVAL["Evaluation gate<br/>macro-F1 ≥ 0.70"]
    EVAL -->|fail| B1["❌ Blocked<br/>not registered"]
    EVAL -->|pass| REG["Register<br/>set staging alias"]
    REG --> KS["Offline KS test vs. production<br/>D < 0.1 per class"]
    KS -->|fail| B2["❌ Blocked"]
    KS -->|pass| DONE["✅ Hand off to cd-model.yml"]

    style B1 fill:#fdd,stroke:#c00
    style B2 fill:#fdd,stroke:#c00
    style DONE fill:#dfd,stroke:#0a0
```

### Figure 6: CD-Model (automatic)

```mermaid
graph TB
    START["ct-model.yml succeeded"] --> LOAD["Staging loads challenger<br/>alongside champion"]
    LOAD --> MHC["Model health check"]
    MHC -->|fail| B1["❌ Blocked"]
    MHC -->|pass| SHADOW["Shadow test starts<br/>score both models on live features"]
    SHADOW --> WAIT["Hourly scheduled run<br/>until 24h window complete"]
    WAIT --> EVALS["Evaluate shadow window<br/>errors, latency, class mix, KS D < 0.2"]
    EVALS -->|fail| B2["❌ Blocked"]
    EVALS -->|pass| ALIAS["Move production alias → vN"]
    ALIAS --> RELOAD["POST /reload<br/>on live production slot"]
    RELOAD --> CHECK["/health reports vN<br/>within 30s?"]
    CHECK -->|no| RB["Move alias back<br/>/reload again"]
    CHECK -->|yes| DONE["✅ Model promoted<br/>code unchanged"]

    style B1 fill:#fdd,stroke:#c00
    style B2 fill:#fdd,stroke:#c00
    style RB fill:#fdd,stroke:#c00
    style DONE fill:#dfd,stroke:#0a0
```

### Figure 7: Chaos & Resilience (release gate + weekly)

```mermaid
graph TB
    TRIGGER["Called by cd-code.yml<br/>OR weekly schedule<br/>OR workflow_dispatch"] --> ENV["Environment: staging only"]
    ENV --> LOAD["k6 load test<br/>ramp-up, sustained"]
    LOAD --> FAULT{"Fault injection"}

    FAULT --> S1["1. Kill live container"]
    FAULT --> S2["2. Corrupt model artifact"]
    FAULT --> S3["3. Registry partition"]
    FAULT --> S4["4. Feature store partition"]
    FAULT --> S5["5. CPU saturation"]
    FAULT --> S6["6. OOM container"]

    S1 --> CHECK
    S2 --> CHECK
    S3 --> CHECK
    S4 --> CHECK
    S5 --> CHECK
    S6 --> CHECK

    CHECK["SLO verification via Prometheus<br/>availability > 99.5%, p99 < 200ms<br/>failover < 10s, model swap < 30s"]
    CHECK -->|all pass| PASS["✅ chaos-suite check passes"]
    CHECK -->|breach| FAIL["❌ Release blocked<br/>issue opened"]

    style PASS fill:#dfd,stroke:#0a0
    style FAIL fill:#fdd,stroke:#c00
```

---

## 12. Key Design Decisions

### Why dual-stream?

Code and models are separate versioned artifacts with independent release cycles. A bug fix to the API shouldn't require retraining, and a retrained model shouldn't require a code release. The running system is the **pairing** of an image tag and a model alias, and the two change on different clocks.

### Why blue/green for code but hot-swap for models?

A code release changes the container, so it needs a second slot to start, check, and cut over without downtime. A model release only changes which weights the running service holds in memory, so redeploying a container would be slower and add risk for no benefit. Moving an alias and calling `/reload` makes both promotion and rollback a single, fast step.

### Why two KS tests?

They answer different questions. The **offline KS test** runs in the model pipeline on recent historical data with a large sample, and cheaply rejects models whose predictions have shifted drastically before anything is deployed. The **shadow test** runs in staging on live features the model has never seen, and checks behavior on current market conditions plus operational health (errors, latency). Both use the KS statistic D as an effect-size threshold rather than a p-value: with thousands of predictions, any two models differ "significantly," and a retrained model is supposed to differ somewhat. KS is applied to predicted class probabilities, which are continuous, not to the discrete class labels.

### Why standard Gitflow?

Gitflow lets a fix found in staging be made directly on the release branch without pulling in unrelated work that has landed on `develop` since the release was cut, and it gives production emergencies a defined `hotfix/*` path. Its usual risks are handled by automation: every push to a release or hotfix branch reruns the full gates (so the commit reaching `main` is always one that passed them), hotfixes go through staging like releases, and the back-merge into `develop` is opened automatically so it can't be forgotten.

### Why a shared feature store?

Staging and production read identical feature values, so staging results transfer directly to production, and a parity failure must come from the model or serving code rather than the data. The trade-off is that staging can affect production through the shared store, so chaos scenarios only ever partition staging *from* the shared services and never disrupt the services themselves.

### Why a local model cache?

The registry partition scenario requires the service to survive MLflow being unreachable. `model_loader.py` caches each downloaded model locally; if the registry is unreachable on startup or `/reload`, it serves the cached model and reports staleness in `/health`.

### Why Feast over a hand-rolled feature pipeline?

Feast prevents **training-serving skew**: training (offline store) and serving (online store) use the same feature view definitions, versioned in Git. A hand-rolled pipeline risks the training script and the serving endpoint computing features differently.

---

## 13. Data Source

**CoinGecko Demo API** (free; API key stored as a GitHub secret and deployed to the streamer via Ansible):

- Limits: 100 calls/min, 10,000 calls/month
- Live polling: one coin every 5 minutes ≈ 8,640 calls/month
- History: one-time 90-day hourly backfill via `/coins/{id}/market_chart`
- Features (computed on hourly-resampled bars so backfill and live data share one definition): price, return_1h, return_6h, volatility_24h, RSI_14, MACD, MACD_signal, volume_zscore
- Label: regime over the next 6 hours (bullish > +1%, bearish < −1%, otherwise flat)

No paid tier is needed for this project's scope.
