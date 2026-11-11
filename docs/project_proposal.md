# Project Proposal: Resilient ML Model Serving with Dual-Stream CI/CD

*Revised at the end of Week 2. Weeks 1 and 2 are built; this revision describes the system as built and the plan for Weeks 3 and 4. Section 14 lists what changed from the original proposal and why.*

## 1. Overview

This project builds an end-to-end **MLOps + DevOps platform** for serving a PyTorch LSTM model that classifies cryptocurrency market regimes (**bullish / bearish / flat**) from a continuously updating CoinGecko price feed. Prices are polled every 5 minutes; the model predicts once per completed hour, for the following 6 hours.

The central design principle is **dual-stream deployment**: code changes and model changes are versioned, tested, and released on independent schedules through separate, fully automated pipelines. Each stream has its own gates in a shared staging environment, and the two converge in production, where a new model is hot-swapped into the already-running service without redeploying the container.

The **DevOps depth area** is **resilience engineering for ML inference**: a chaos and stress testing suite that runs as a release gate on every code release, targeting 6 ML-specific failure modes with defined SLOs the system must hold under fault conditions.

A second theme emerged while building: **reproducibility**. All market data lands in an append-only archive that records when each value was received, so any training set, backtest or past feature window can be rebuilt exactly as it was known at a given time.

### Technology Stack

| Layer | Technology |
|---|---|
| Language and tooling | Python 3.12, uv (locked dependencies), ruff, pytest |
| API | FastAPI + Uvicorn |
| ML | PyTorch LSTM; MLflow 3 (tracking + model registry with login, SQLite metadata, S3 artifacts) |
| Data | CoinGecko Demo API; bitemporal raw archive (Parquet in S3); DVC for the original backfill file |
| Feature store | Point-in-time feature store built for this project: offline reads from the raw archive (`as_of`), Redis online store |
| Container | Docker (CPU-only PyTorch, non-root), GHCR |
| Cloud | AWS: ops instance (t3.medium), S3, IAM roles (no long-lived keys), on-demand GPU instances |
| IaC / Config | systemd units in the repo (ops instance); Ansible for staging and production (Week 3) |
| CI/CD | GitHub Actions on a self-hosted runner (6 workflows) |
| GPU training | On-demand EC2 g4dn.xlarge registered as a one-job runner; CPU option |
| Monitoring | Prometheus, Grafana (dashboard + drift and accuracy alerting) |
| Chaos / Load | k6, stress-ng, custom chaos scripts |
| Branching | Gitflow (main / develop / feature / release / hotfix) |

---

## 2. Requirements Mapping

| # | Requirement | Where It Is Met | Status |
|---|---|---|---|
| 1 | **GitHub Actions** | Six workflows: `ci-code.yml`, `train.yml`, `ct-model.yml`, `cd-code.yml`, `cd-model.yml`, `chaos.yml` | 3 built, 3 in Weeks 3–4 |
| 2 | **Linting step** | `ci-code.yml` → `ruff check` + `ruff format --check` on every PR to `develop`; also checks the MLflow server's lockfile is current | Built |
| 3 | **Testing step** | `ci-code.yml` → `pytest` (over 200 tests, about 98% coverage against an 80% gate, reported in the job summary); **model regression gate**: a frozen reference model on frozen data must keep its recorded macro-F1 (0.387, floor 0.377) and match saved predictions on 16 windows (train/serve parity); **container smoke test** (`docker` job); **data check** (`dvc pull`) | Built |
| 4 | **Secret management through GitHub** | Repository secrets: `MLFLOW_PIPELINE_PASSWORD`, `RUNNER_ADMIN_TOKEN` (fine-grained, Administration only). No AWS keys anywhere: the ops and GPU instances use IAM roles. Server-side secrets (CoinGecko key, Redis and MLflow passwords) live in `chmod 600` files on the ops instance, never in the repo. GitHub Environments (`staging`, `production`) for deployment secrets in Week 3. | Built; Environments in Week 3 |
| 5 | **Ansible playbook to configure staging/test environment** | `ansible/playbooks/configure_env.yml` against `inventory/staging.ini`: Docker, Nginx, app env config, blue/green upstream. Same playbook for production. | Week 3 |
| 6 | **Branch protection rules** | `develop` (default): PR required, required checks `lint`, `test`, `model-regression`, `docker`, `data`, merge commits only. `main`: PR required, staging checks required, merges by the release bot. Approvals set to 0 (GitHub doesn't allow approving your own PR); required checks enforce the gates. | `develop` built; `main` rules in Week 3 |
| 7 | **Release branch trigger** | `cd-code.yml` on `push: branches: ['release/*', 'hotfix/*']`; every push reruns the staging gates | Week 3 |
| 8 | **Deployment strategy** | **Code:** blue/green via Ansible and Nginx. **Model:** alias-based promotion and hot-swap: evaluation gate → offline KS test → `staging` alias → staging health check + shadow test → `production` alias → `/reload` | Model stream to `staging` built; rest in Week 3 |
| 9 | **Deployment in a container** | Slim CPU-only image in GHCR, non-root, health check. The model isn't baked in: the service loads `models:/crypto-watch-regime@production` from MLflow at startup over REST, caching each version locally | Image and loading by alias built; deployment in Week 3 |
| 10 | **ML / AI component** | PyTorch LSTM regime classifier on hourly features, versioned in the MLflow registry, retrained daily by `ct-model.yml` | Built |
| 11 | **GPU training** | `train.yml` with `device: gpu` launches an on-demand g4dn.xlarge that registers a one-job GitHub runner, verifies `nvidia-smi` and `torch.cuda.is_available()`, trains with CUDA PyTorch, and is terminated afterwards (2-hour hard cap) | Built |
| 12 | **Feature store** | Point-in-time feature store: offline side computes bars and features from the raw archive as known at any time (`as_of`); online side keeps the latest 24-hour window per coin in Redis; the streamer materializes it each hour with the same code training uses; parity tests prove served windows equal training windows exactly | Built |
| 13 | **DevOps depth: chaos & resilience testing** | `chaos.yml` (called by `cd-code.yml` on every release, plus weekly) + `chaos/`: 6 fault-injection scenarios, k6 load, SLO verification | Week 4 |
| 14 | **Robust runtime monitoring** | Prometheus + Grafana: latency, request rate, errors, live model and code version, feature freshness, input drift, delayed accuracy on resolved predictions; drift alert triggers retraining | `/metrics` and freshness built; dashboards and alerts in Week 4 |

---

## 3. Architecture

### Figure 1: Pipeline Overview

![Dual-stream pipeline](pipeline.png)

The code stream (left) and model stream (right) each pass through their own gates before reaching production. Any failed gate stops that release (red) without affecting the other stream or the live system. A drift alert from production monitoring feeds back into the retrain trigger, closing the loop.

### Figure 2: System Components

```mermaid
graph TB
    subgraph AWS["AWS"]
        S3["S3 bucket<br/>raw archive, DVC, MLflow artifacts, backups"]
        subgraph OPS["Ops instance (t3.medium)"]
            STREAM["Streamer<br/>systemd timer, every 5 min"]
            REDIS["Redis<br/>online feature store"]
            MLF["MLflow server<br/>tracking + registry, login"]
            RUNNER["CI runner<br/>(own instance in Week 3)"]
        end
        GPU["GPU instance g4dn.xlarge<br/>one job, then terminated"]
        subgraph STG["Staging host (Week 3)"]
            S_API["FastAPI service<br/>staging model"]
        end
        subgraph PRD["Production host (Week 3)"]
            P_API["FastAPI service<br/>/predict /health /metrics /reload"]
        end
        PROM["Prometheus + Grafana (Week 4)"]
    end

    CG["CoinGecko Demo API"] --> STREAM
    STREAM -->|raw rows with received_at| S3
    STREAM -->|latest 24h window| REDIS
    GPU -->|reads raw archive| S3
    GPU -->|logs runs, registers| MLF
    RUNNER -->|launches, terminates| GPU
    MLF --> S3
    REDIS --> S_API
    REDIS --> P_API
    MLF -->|"@staging"| S_API
    MLF -->|"@production"| P_API
    S_API --> PROM
    P_API --> PROM
    PROM -->|drift alert| GH["GitHub repository_dispatch<br/>→ ct-model.yml"]
```

The ops instance is the only writer of the raw archive; everything else reads it from S3. Staging and production run the same image and the same Ansible roles and share the feature store and registry, so staging results transfer directly to production.

### Dual-Stream Deployment

```
CODE CHANGES (Git)                  MODEL CHANGES (Registry)
──────────────────                  ────────────────────────
• Feature branch → PR → CI          • Retrain: daily / drift alert / manual
• Merge to develop                  • Training set: raw archive as of now
• Cut release/v1.x.y                • Train on GPU (or CPU) → MLflow
• Docker build → GHCR               • Evaluation gate: beat every baseline
• Deploy to staging                 • Register candidate version
• Health check + chaos suite        • Offline KS test vs. production model
  (fixes pushed to release branch)  • Move "staging" alias (= deploy to staging)
• Merge release → main              • Staging: model health check + shadow test
• Promote same image to prod        • Move "production" alias
• Tag v1.x.y on main                • /reload hot-swap (no redeploy)
• Back-merge release → develop

     ↓ both converge in one running system ↓

  RUNNING SYSTEM = Docker image (code) + "production" model alias
  Image tag:   ghcr.io/<owner>/crypto-watch:v1.3.0
  Model alias: models:/crypto-watch-regime@production → v7
```

---

## 4. Release Flow in Detail

### 4.1 Code Stream

The code stream follows standard **Gitflow** (rules in `CONTRIBUTING.md`).

1. **CI (PR to `develop`):** ruff; pytest with the 80% coverage gate; the model regression gate (the frozen reference model run through the new code's feature and inference path, which catches code changes that silently break predictions); a container build and smoke test; and a check that DVC-tracked data is in S3.
2. **Cut release:** `release/v1.x.y` from `develop`.
3. **Build:** every push to the release branch triggers `cd-code.yml`, which reruns lint and tests, builds the image, and pushes it to GHCR.
4. **Staging:** Ansible deploys the image to staging with the same blue/green `deploy.yml` used in production, so the cutover itself is rehearsed. Then:
   - **Health check:** container up, `/health` returns 200 with a loaded model and fresh features, one end-to-end prediction succeeds through Nginx.
   - **Chaos suite:** `chaos.yml` runs all 6 scenarios under k6 load and verifies SLOs.

   If either fails, the fix is committed to the release branch and the push reruns steps 3–4.
5. **Merge release → main:** the release bot opens a PR to `main` with auto-merge on the staging checks.
6. **Production:** the push to `main` deploys the **same image digest** that passed staging via blue/green, and tags `v1.x.y`. The new container loads whatever the `production` alias points to.
7. **Back-merge:** the bot opens a PR merging the release branch into `develop`.

**Hotfixes:** the immediate response is a blue/green rollback to the previous slot; the fix goes on `hotfix/v1.x.y+1` from `main` and follows steps 3–7, including the chaos suite.

### 4.2 Model Stream

Steps 1–6 are built (`ct-model.yml`, `train.yml`, `model.validate`); 7–8 come in Week 3.

1. **Retrain trigger:** daily at 07:23 UTC, a drift alert (`repository_dispatch` type `drift-detected`), or manual dispatch with a GPU/CPU choice. One run at a time.
2. **Build training set:** hourly bars and features from the raw archive **as of the run's start**. The run records that `as_of` and its first and last bar, so it can be rebuilt exactly later, whatever data arrives afterwards.
3. **Train** on an on-demand GPU (scheduled runs) or the CI runner's CPU (faster for today's model). Parameters, metrics, per-epoch history, data lineage, git commit and model file are logged to MLflow.
4. **Evaluation gate:** the model must beat **every baseline** (always "flat", and persistence: repeat the last 6 hours' regime) on test macro-F1 over the same time-ordered test period. The current model scores 0.472 against persistence's 0.374. If it passes, it's registered as a new version tagged `evaluation=passed`, with no alias.
5. **Offline KS test vs. production:** the candidate and the `production` model each predict the last week of hours (168), and for each regime a two-sample KS test compares their predicted-probability distributions. Pass: every statistic below the threshold (0.3 today; see below). The first model has nothing to compare against, so the test is skipped.
6. **Deploy to staging:** on pass, the `staging` alias moves to the candidate. On failure, aliases don't change and the run is marked blocked. Every outcome is tagged on the model version.
7. **Staging (`cd-model.yml`):** the staging service loads `@staging` alongside `@production`.
   - **Model health check:** loads from the registry, input schema matches the feature store's columns, train/serve parity on saved windows, valid outputs (no NaN, probabilities sum to 1), latency and memory within limits, `/reload` works, and it runs on the code currently in production.
   - **Shadow test:** each completed hour, the staging service scores both models on the same live features and logs both predictions; no traffic is served. Predictions are hourly, so the window is **72 hours (72 paired predictions)**. Pass: no errors, p99 latency within SLO, no class above 90% of predictions. *(Revised in Week 4: a per-class KS check against the champion was planned here and removed; see section 14.)* The window is a config value; the demo uses a shorter one and says so.
8. **Promote:** move the `production` alias, `POST /reload` on the live slot, and confirm `/health` reports the new version within 30 seconds, moving the alias back automatically if not. Until Week 3 this step is a command (`model.promote`), which also handles rollback.

The shadow window is longer than one workflow run should last, so `cd-model.yml` is split: one run starts the shadow test, and an hourly scheduled run evaluates finished windows and promotes or blocks.

**Calibrating the KS threshold (Week 4).** The first real comparison, version 4 (GPU) against version 3 (CPU) trained an hour apart on the same data with the same seed, gave KS statistics of 0.24–0.29: just under 0.3, from training noise alone. The threshold will be set from measured differences between equivalent retrains (several seeds, CPU and GPU) rather than guessed. The gate uses the statistic, not the p-value: hourly samples are strongly correlated, so p-values overstate the evidence. *Done in Week 4 (#61): the noise turned out to be the model's, so the model became a 5-member seed ensemble and the threshold 0.6; see section 14 and `docs/ops/retraining.md`.*

### 4.3 Monitoring and the Feedback Loop

- **Latency, request rate, errors:** per-route Prometheus metrics (built).
- **Live model and code version:** on `/health` (content hash and registry version) and `/metrics`.
- **Feature freshness:** `/health` reports the newest stored hour and its age (built). Live `/predict` refuses with 503 when the window is older than 75 minutes, since the streamer normally writes it within minutes of each hour closing. Alert on the same condition.
- **Input drift:** KS statistic of each live feature over the last 7 days (168 hourly values) versus its training distribution, with thresholds set from measured week-to-week variation. Crossing it for several hours fires a webhook that dispatches `ct-model.yml`.
- **Delayed accuracy:** a prediction's true regime is known 6 hours later. Rolling 7-day macro-F1 on resolved predictions is compared with the persistence baseline on the same hours; alert if the model falls below it. Accuracy alone isn't useful here, since always predicting "flat" is about 80% accurate.

**Regime labels:** bullish if the next 6-hour return is above +1%, bearish if below −1%, otherwise flat. The thresholds are chosen to be meaningful to a trader; the resulting imbalance (~80% flat) is handled in training with class weights and in evaluation with macro-F1.

### 4.4 Development Process

Even as a single-developer project, all work follows the same GitHub process a team would:

- **An issue for every feature**, with acceptance criteria, assigned, in weekly milestones. Ideas beyond the course are filed with a `future-work` label (#45–#49).
- **Feature branches from `develop`** (`feature/<issue#>-<short-name>`), **small Conventional Commits**, and **a PR for every merge** with `Closes #<issue>`. Squash merging is disabled.
- **AI-assisted development is disclosed:** commits carry a `Co-Authored-By` trailer.
- **Changes from an issue's plan are recorded in its PR** (for example, #35 replaced Feast; #40 dropped CML; #39 left alias moves to the pipeline).

---

## 5. Chaos & Resilience Suite (DevOps Depth)

All scenarios run against **staging only**. Nothing touches the shared services.

| # | Scenario | What It Proves | Tool |
|---|---|---|---|
| 1 | Kill live container mid-request | Nginx retries on the standby slot; no 5xx returned; container restarts | `docker kill` |
| 2 | Corrupt model artifact | `/reload` rejects the bad model and keeps serving the current one | Overwrite the cached `model.pt` |
| 3 | Registry partition (staging cut off from MLflow) | Service starts from its locally cached model version (built: `app/registry.py`) and reports it on `/health` | `iptables` DROP rule |
| 4 | Feature store partition (staging cut off from Redis) | Live `/predict` returns 503 "unavailable" within the 5-second Redis timeout instead of hanging; `/health` reports `unavailable`; recovers when the partition lifts (built: `app/live.py`) | `iptables` DROP rule |
| 5 | CPU saturation + load | p99 stays under SLO; requests queue rather than drop | `stress-ng` + `k6` |
| 6 | OOM the container | OOMKilled → restart → model reloads → serving again in < 30s | Docker `--memory` limit |

Building the CI runner gave a real-world preview of scenario 6: on the 4 GB ops instance, a test job was OOM-killed and systemd took the whole runner service down with it. The fix (`OOMPolicy=continue`, `Restart=always`, a swap file, and trimming MLflow's worker processes) is documented in `docs/ops/ci-runner.md`, and moving the runner to its own instance is planned (#53).

### SLOs

```yaml
objectives:
  availability: 99.5%        # < 21.6 min downtime / month
  latency_p99: 200ms         # inference response time
  model_swap_time: 30s       # /reload completes within 30s
  failover_time: 10s         # traffic served by the standby slot within 10s
```

---

## 6. Repo Structure

Built (Weeks 1–2), with Weeks 3–4 additions marked.

```
crypto-watch/
├── app/                      # serving: FastAPI /predict /health /metrics (+ /reload, Week 3)
│   ├── live.py               #   live window from Redis, freshness, 503 reasons
│   ├── registry.py           #   load by alias over MLflow REST, cache by version
│   ├── predictor.py, metrics.py, schemas.py, main.py
│   └── tests/
├── features/                 # hourly bars, indicators, feature table
├── feature_store/            # offline (raw archive, as_of), online (Redis), materialize, parity tests
├── streamer/                 # CoinGecko client, raw archive, live streamer with gap filling
├── model/                    # labels, dataset, LSTM, train, evaluate, tracking, validate, promote
│   └── regression/           #   frozen reference model + data for the CI regression gate
├── scripts/                  # container smoke test, training summary
├── ops/
│   ├── systemd/              #   streamer, MLflow server, MLflow backup units
│   ├── mlflow/               #   MLflow server's own locked environment
│   ├── gpu/                  #   GPU launcher and boot script
│   └── iam/                  #   least-privilege policies
├── docs/
│   ├── ops/                  #   aws, archive, redis, mlflow, gpu, retraining, ci-runner
│   ├── pipeline.svg, pipeline.png
│   └── project_proposal.md
├── .github/workflows/        # ci-code, train, ct-model (+ cd-code, cd-model, chaos)
├── ansible/                  # Week 3: inventories, configure_env.yml, deploy.yml, roles
├── chaos/                    # Week 4: experiments, k6 load, SLO checker
├── monitoring/               # Week 4: Prometheus config, Grafana dashboards and alerts
├── Dockerfile, pyproject.toml, uv.lock
└── README.md, CONTRIBUTING.md
```

---

## 7. Plan (4 Weeks)

### Week 1: App, CI, Container (done)

Project skeleton with uv; CI with lint, tests and coverage; `/health`, `/metrics`, `/predict`; 90-day backfill tracked with DVC; features, labels, LSTM with baselines; model regression gate; Dockerfile and smoke test (#1–#12, #16, #20).

### Week 2: Data Platform, Feature Store, MLflow, GPU, Retraining (done)

| Issue | Delivered |
|---|---|
| #32–#34 | Hourly archive alongside 5-minute data; S3 bucket, IAM role and DVC remote; bitemporal raw archive with `received_at`, migrated history |
| #35 | Point-in-time feature store (offline + Redis) with parity tests; training records its `as_of` |
| #36 | Live streamer every 5 minutes with gap filling (one call recovers any outage up to 90 days) |
| #37 | Live `/predict` from Redis, with freshness and 503 reasons |
| #38 | MLflow server with login, separate environment, daily backups |
| #39 | Training logged to MLflow; registration on the evaluation gate; serving loads by alias |
| #40 | On-demand GPU training on one-job EC2 runners, with cost guardrails |
| #41 | `ct-model.yml`: evaluation gate, KS test, `staging` alias; GPU/CPU choice; `model.promote` |

### Week 3: CD, Ansible, Blue/Green, Shadow

| Day | Task | Deliverable |
|---|---|---|
| 1 | Move the CI runner to its own instance with a narrow role (#53); staging and production hosts | Isolated CI, hosts up |
| 2 | Ansible: `configure_env.yml` and blue/green `deploy.yml` (proven first with a static page); security groups for Redis and MLflow from the hosts | Deploy playbook |
| 3 | `cd-code.yml`: release push → build → staging → health check → PR to `main` → same digest to production → tag → back-merge | Code CD |
| 4 | `/reload` and challenger loading; `cd-model.yml`: staging model health check, shadow logging | Model in staging |
| 5 | Shadow evaluation on an hourly schedule; automatic promotion with rollback | Model CD |

**Exit criteria:** cut `release/v1.0.0` → staging → production with no manual steps; retrain → shadow test → automatic promotion → `/reload` → new model serving.

### Week 4: Chaos, Monitoring, Demo, Report

| Day | Task | Deliverable |
|---|---|---|
| 1 | Prometheus + Grafana: dashboard, freshness, drift, delayed accuracy, alerts, drift webhook → `ct-model.yml` | Monitoring + feedback loop |
| 2 | k6 load script; chaos scenarios 1, 5, 6 | 3 scenarios |
| 3 | Scenarios 2, 3, 4; SLO checker; `chaos.yml` gating `cd-code.yml` | All 6 gating releases |
| 4 | Calibrate the KS thresholds from measured training noise; full run, fixes; record the demo | Calibrated gates, video |
| 5 | README, report, screenshots | Final deliverables |

**Exit criteria:** a 10-minute video showing the dual-stream story: code release through staging gates to production → retrain → shadow test → hot-swap → injected drift triggers retraining → a chaos failure blocks a bad release.

---

## 8. Risk & Mitigation

| Risk | Mitigation |
|---|---|
| CoinGecko Demo limits (10,000 calls/month) | One streamer: 288 calls/day for 5-minute data, plus hourly data only when 12+ hours behind (~8,700/month). The newest hour comes from the 5-minute series, so serving doesn't need extra calls. |
| GitHub-hosted runners disabled for the organization | Self-hosted runner on AWS; moving to its own instance (#53) |
| GitHub artifact storage quota exhausted | No workflow uses artifacts: reports go to job summaries, models and metrics to MLflow and S3 |
| No third-party services allowed | Coverage reported in-GitHub (no Codecov); all services self-hosted on AWS |
| Memory pressure on the 4 GB ops instance (a test job was OOM-killed) | One MLflow worker, no MLflow task runner, swap file, runner restart override; CI runner moving off the instance (#53) |
| GPU quota or capacity unavailable | Launcher waits up to 15 minutes, then fails visibly; CPU training available; on-demand only (spot quota is 0) |
| Runaway GPU cost | One-job runners, shutdown scheduled 2 hours after boot, terminate on any outcome, give up if the runner doesn't come online, one run at a time; about $0.25 per run |
| KS threshold at the level of training noise | Calibrate from measured equivalent retrains (Week 4) |
| Shadow window too long for the demo | Window length is a config value; use a short window in the demo and say so |
| Release bot permissions | GitHub App token scoped to this repo; only the bot merges into `main` |
| Grafana webhook can't call `repository_dispatch` directly | A small relay that reformats the alert and forwards it with a token |
| Shared services are a single point of failure | Out of scope to make highly available; chaos never targets them; backups of the MLflow databases and versioned S3 |
| Blue/green Nginx upstream not switching | Prove it with a static-page container first; fallback: rolling restart |
| Scope creep | Out-of-scope list below; future ideas filed as `future-work` issues |

---

## 9. Out of Scope (Documented for Report)

- Kubernetes / Helm (Ansible + Docker is sufficient)
- Kafka or other streaming infrastructure (the streamer writes the archive and Redis directly)
- Live-traffic A/B testing (shadow testing gives the signal without user impact)
- High availability for shared services (Redis, MLflow, Prometheus)
- GPU inference (a prediction is faster on CPU at this model size; see `docs/ops/gpu.md` for when a GPU would pay off)
- Spot instances (account quota is 0)
- Terraform (AWS resources are few and documented as CLI steps)

**Future work (filed as issues):** exchange OHLCV data for true hourly volume and high/low prices (#45); multi-year history for training and backtesting (#46); walk-forward evaluation (#47); a volatility-scaled regime threshold (#48); feature ablation (#49). The longer-term aim is a backtesting platform for data scientists, which the point-in-time archive was designed to support.

---

## 10. Deliverable Checklist

- [x] Development follows Gitflow: issue per feature, feature branch + PR per issue
- [x] Branch protection on `develop` with required checks
- [x] `ci-code.yml`: lint, tests with coverage gate, model regression gate, container smoke test, data check
- [x] Bitemporal raw archive in S3 with live streamer and gap filling
- [x] Point-in-time feature store (offline + online) with parity tests
- [x] MLflow tracking + registry with login, lineage, aliases (4 versions so far)
- [x] GPU training on on-demand EC2 runners (and CPU option)
- [x] `ct-model.yml`: evaluation gate + offline KS test + `staging` alias
- [ ] Branch protection on `main`, release and hotfix branches, `cd-code.yml`
- [ ] Ansible playbooks (environment config, blue/green deploy)
- [ ] `cd-model.yml`: staging health check, shadow test, automatic promotion and rollback, `/reload`
- [ ] Grafana dashboard and alerts; drift-triggered retraining
- [ ] 6 chaos scenarios + k6 load + SLO verification, gating every release
- [ ] Calibrated KS thresholds
- [ ] Recorded demo (10 min continuous)
- [ ] README with architecture and "how to reproduce"; final report

---

## 11. Workflow Diagrams

### Figure 3: CI-Code (PR to develop)

```mermaid
graph LR
    PR["Pull Request<br/>to develop"] --> LINT
    LINT["lint<br/>ruff check + format<br/>lockfiles current"] -->|pass| TEST
    LINT -->|fail| F1["❌ PR blocked"]
    TEST["test<br/>pytest, coverage ≥ 80%"] -->|pass| GATE
    TEST -->|fail| F2["❌ PR blocked"]
    GATE["model-regression<br/>frozen reference model, new code<br/>macro-F1 ≥ 0.377 + parity"] -->|pass| DOCK
    GATE -->|fail| F3["❌ PR blocked"]
    DOCK["docker<br/>build + smoke test"] -->|pass| DATA
    DOCK -->|fail| F4["❌ PR blocked"]
    DATA["data<br/>dvc pull"] -->|pass| MERGE["✅ Merge allowed"]
    DATA -->|fail| F5["❌ PR blocked"]

    style F1 fill:#fdd,stroke:#c00
    style F2 fill:#fdd,stroke:#c00
    style F3 fill:#fdd,stroke:#c00
    style F4 fill:#fdd,stroke:#c00
    style F5 fill:#fdd,stroke:#c00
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

### Figure 5: CT-Model (daily / drift alert / manual)

```mermaid
graph TB
    TRIGGER["cron 23 7 * * *<br/>OR repository_dispatch: drift-detected<br/>OR workflow_dispatch (gpu or cpu)"] --> DEV{"device"}
    DEV -->|gpu| LAUNCH["Launch g4dn.xlarge<br/>one-job runner"]
    LAUNCH --> VERIFY["nvidia-smi<br/>CUDA PyTorch<br/>torch.cuda.is_available"]
    DEV -->|cpu| OPSR["Ops runner"]
    VERIFY --> TSET
    OPSR --> TSET
    TSET["Training set<br/>raw archive as of now"] --> TRAIN["Train LSTM<br/>log to MLflow"]
    TRAIN --> EVAL["Evaluation gate<br/>beat every baseline"]
    EVAL -->|fail| B1["❌ Blocked<br/>not registered"]
    EVAL -->|pass| REG["Register candidate<br/>evaluation=passed"]
    REG --> KS["Offline KS test vs. production<br/>last 168 hours, per regime"]
    KS -->|fail| B2["❌ Blocked<br/>aliases unchanged"]
    KS -->|pass, or no production yet| STG["✅ staging alias → candidate"]
    TRAIN -.->|gpu| TERM["Terminate instance<br/>(always)"]

    style B1 fill:#fdd,stroke:#c00
    style B2 fill:#fdd,stroke:#c00
    style STG fill:#dfd,stroke:#0a0
```

### Figure 6: CD-Model (Week 3)

```mermaid
graph TB
    START["staging alias moved"] --> LOAD["Staging loads @staging<br/>alongside @production"]
    LOAD --> MHC["Model health check"]
    MHC -->|fail| B1["❌ Blocked"]
    MHC -->|pass| SHADOW["Shadow test<br/>both models score each hour"]
    SHADOW --> WAIT["Hourly scheduled run<br/>until 72h window complete"]
    WAIT --> EVALS["Evaluate window<br/>errors, latency, class mix, KS"]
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

### Figure 7: Chaos & Resilience (release gate + weekly, Week 4)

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

A code release changes the container, so it needs a second slot to start, check, and cut over without downtime. A model release only changes which weights the running service holds, so moving an alias and calling `/reload` makes both promotion and rollback a single, fast step.

### Why are aliases deployments?

Services load `@staging` and `@production`, never version numbers, so moving an alias *is* deploying. Every gate therefore runs before the alias it guards: the evaluation gate before registering, the KS test before `staging`, the staging checks before `production`. A candidate that fails stays in the registry with its tags for inspection, but never reaches an environment.

### Why a bitemporal raw archive?

Every row records both the time it describes and when it was received, and nothing is overwritten. A read "as of" any moment returns exactly what was known then, so every training run is reproducible from its recorded `as_of`, later revisions or imported history can't change it, and backtests can't accidentally see the future. This is also the foundation for the planned backtesting platform.

### Why our own feature store instead of Feast?

Feast pins older versions of pandas, uvicorn and prometheus-client than this project uses, so it couldn't share an environment with the API. More importantly, its offline store can't reproduce what was known before a revision arrived, which the raw archive already does, and Feast doesn't compute features itself. The feature store here is small: offline reads through the archive's `as_of`, a Redis key per coin for the latest window, and one function that both training and serving use, with parity tests proving served windows equal training windows exactly. Its narrow interface means Feast or another store could be put behind it later if many teams start sharing features.

### Why hourly predictions from a 5-minute feed?

The model works on completed hourly bars, matching the 90-day hourly history available for training. Polling every 5 minutes keeps the archive's 5-minute series for future models, and CoinGecko's 5-minute point at the top of each hour is identical to its hourly point, so the newest hour is available within one poll of closing without extra API calls.

### Why is the GPU optional?

For this model, the GPU is a DevOps exercise: training takes about a minute on CPU, and a prediction is faster on CPU than the round trip to a GPU. The GPU path builds the machinery (on-demand one-job runners, CUDA kept out of every other environment, cost guardrails, least-privilege roles) for when models grow. Scheduled retraining uses it so it stays exercised; manual runs can choose the CPU.

### Why two KS tests?

The **offline KS test** runs in the pipeline on a week of recent history and cheaply rejects models whose behavior has shifted drastically before anything is deployed. The **shadow test** runs in staging on live features neither model has seen and also checks operational health. Both use the KS statistic as an effect-size threshold, not a p-value, on predicted probabilities (continuous), not class labels.

### Why serve models over REST without the MLflow client?

Serving needs two calls (which version an alias points to, and its model file). The MLflow client would bring dozens of packages into the serving image, including its own version limits on FastAPI and uvicorn. MLflow itself runs from a separate locked environment for the same reason. Training uses the client, in a dependency group the image doesn't install.

### Why standard Gitflow?

A fix found in staging is made directly on the release branch without pulling in unrelated work from `develop`, and production emergencies have a defined `hotfix/*` path. Automation covers its usual risks: every push reruns the gates, hotfixes go through staging, and the back-merge is opened automatically.

### Why a shared feature store and registry?

Staging and production read identical features and models, so staging results transfer directly, and a failure must come from the code or model rather than the data. Chaos scenarios therefore only partition staging *from* the shared services and never disrupt them.

---

## 13. Data Source

**CoinGecko Demo API** (free; key stored only on the ops instance):

- Limits: 100 calls/min, 10,000 calls/month
- Live: the last day of 5-minute data every 5 minutes (288 calls/day); the last 2 days of hourly data whenever the archived hourly series is 12+ hours behind, or more after an outage (≈60 calls/month)
- History: CoinGecko serves 90 days of hourly data for free; the raw archive holds hourly data from August 2026 onward and keeps growing
- Bars: completed hourly bars (closing price, and CoinGecko's rolling 24-hour volume)
- Features: return_1h, return_6h, volatility_24h, RSI_14, MACD and MACD signal (as a fraction of price), volume_zscore (over one week); 24 hours of these form one model input
- Label: regime over the next 6 hours (bullish > +1%, bearish < −1%, otherwise flat)

**Known limitation:** CoinGecko's free API gives only a rolling 24-hour volume, not per-hour volume or high/low prices, which limits the volume and volatility features. Exchange candle data would fix this (#45).

---

## 14. Changes from the Original Proposal

| Area | Original | Now | Why |
|---|---|---|---|
| Prediction cadence | Every 5 minutes | Once per completed hour (5-minute polling continues) | Training history is hourly; the newest hour comes from the 5-minute feed |
| Shadow window | 24 hours, 288 paired predictions | 72 hours, 72 paired predictions | Hourly predictions; a longer window keeps a usable sample |
| Feature store | Feast | Point-in-time store on the raw archive + Redis | Dependency conflicts; the archive is stricter about point-in-time correctness |
| Data storage | Feast offline store (SQLite/Parquet) | Bitemporal raw archive in S3, `received_at` on every row | Reproducible training and honest backtests |
| GPU training | CML runner | Own launcher: one-job EC2 runner, terminated after; CPU option | CML hasn't been maintained since May 2025 |
| Evaluation gate | macro-F1 ≥ 0.70 | Beat every baseline (always flat, persistence) | 0.70 isn't realistic for 6-hour crypto regimes; beating the baselines is what matters |
| Regression gate | Production model, macro-F1 ≥ 0.70 | Frozen reference model and data, within 0.01 of recorded macro-F1, plus parity | Deterministic and independent of whatever is in production |
| Offline KS threshold | D < 0.1 per class | < 0.3 for now, to be calibrated from measured training noise | Two equivalent retrains differed by 0.24–0.29 |
| Order of KS and `staging` | Register with `staging`, then KS | Register without alias; KS; then `staging` | Aliases are deployments, so gates come first |
| CI runners | GitHub-hosted | Self-hosted on AWS | GitHub-hosted runners are disabled for the organization |
| Coverage reporting | Codecov | GitHub job summary | No third-party services; artifact quota exhausted |
| Secrets | CML and MLflow credentials as repo secrets | Instance roles, no AWS keys; MLflow login with separate accounts | Least privilege; MLflow has no login by default |
| Monitoring windows | 24-hour drift and accuracy | 7-day windows; macro-F1 vs. persistence | Hourly data gives 24 points a day; accuracy is misleading with 80% flat |
| Offline KS outcome (Week 4) | Block if any class's KS is over the threshold | Threshold 0.6 from measured noise of 5-member ensembles; beyond it, an automatic review (class share, training data, head-to-head macro-F1 on unseen hours) accepts or rejects | A single model's seed noise reached KS 0.81; a better model is supposed to differ, and KS can't tell better from broken |
| Shadow test behaviour check (Week 4) | Per-class KS against the champion below a looser threshold | Reported, not judged; the shadow test judges errors, latency and class share | Live, without labelled outcomes, a difference can't be called better or worse; the first ensemble failed on probability shape while making identical decisions |
