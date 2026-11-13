# Status Report: ML Model Serving with Dual-Stream CI/CD

Subramanian Iyer (siyer5) · 2026-11-12 · Repository: [siyer5_ncstate/crypto-watch](https://github.com/siyer5_ncstate/crypto-watch)

## Statement on Progress

As shown in my deployment pipeline figure (reproduced below from my project proposal), both streams are built end to end and running unattended on AWS. They meet in one production service, which a monitoring loop watches.

<p align="center"><img src="docs/proposal_pipeline.jpg" alt="Deployment pipeline: code stream and model stream converging on a live blue/green service, with monitoring" width="420"></p>

<p align="center"><em>Deployment pipeline figure, reproduced from my project proposal.</em></p>

**Code stream (left column): complete.**
- **feature/xyz → PR to Dev:** I follow Gitflow, with one issue and one feature branch per change. Required checks protect `develop`.
- **Lint/unit tests/model regression test:** `ci-code.yml` runs ruff, pytest with a coverage gate, a model regression gate, a container smoke test and a data check. Any failure blocks the merge.
- **Cut release → Docker build → Deploy to staging:** pushing a `release/*` branch starts `cd-code.yml`. It builds the image, pushes it to GHCR, and deploys it to staging with an Ansible blue/green playbook.
- **Health + chaos check:** the chaos suite runs against staging under load and is a required check on `main`. A failure blocks the release.
- **Merge to main → Live blue/green cutover:** a bot merges the release into `main`. The same image digest is deployed blue/green to production, and then the release is tagged and merged back into develop.
- Ten releases have gone through this path, v1.0.0 to v1.8.1. The last one shipped today.

**Model stream (right column): complete.**
- **Retrain:** `ct-model.yml` retrains daily, on a drift alert, or by hand.
- **Build feature set:** a point-in-time feature store rebuilds the training set from an append-only archive of the CoinGecko stream, which is polled every 5 minutes.
- **Train:** training runs on an on-demand GPU instance, or on CPU. It produces a 5-member seed ensemble.
- **Evaluate:** the model must beat the always-flat and persistence baselines on macro-F1. Otherwise it is blocked.
- **Stage in registry:** the model is registered in MLflow under the `staging` alias.
- **KS test:** an offline KS test compares the candidate with production. Its threshold is calibrated from measured training noise (0.6).
- **Deploy to staging:** staging hot-swaps the candidate in through `/reload`, without redeploying the container.
- **Health + shadow test:** `cd-model.yml` runs hourly. It checks the candidate's health, then shadow-tests it against production's current model on live data.
- **Live model:** a passing candidate gets the `production` alias and is hot-swapped into production, with automatic rollback.
- On 2026-11-12 at 07:42 UTC, version 12 became the first model to go from a scheduled retrain to production with no one touching it.

**Monitor (bottom): complete.**
- Prometheus and Grafana track request metrics, data freshness, input drift and delayed prediction accuracy.
- Alerts include `FeatureDrift` (which triggers retraining), `OnlineStoreUnreachable` and `ProductionModelStale`.

**Area of depth: chaos engineering for ML inference.**
- The suite, `chaos.yml`, is driven by `chaos/run.py` and `chaos/host.sh`.
- It injects faults into staging while k6 generates load. A probe sends a live request every 0.25 s to time outages. Staging is always restored afterwards.
- Every scenario is judged against these SLOs:
  - availability of at least 99.5%
  - `/predict` p99 under 200 ms
  - failover under 10 s
  - crash or OOM recovery under 30 s
  - `/reload` under 30 s
- All six failure modes from the proposal are covered (the scenarios added beyond them are under Beyond the Proposal):

| Proposal failure mode | Scenario | What the system does |
|---|---|---|
| 1. Container killed mid-request | `kill-live` (SIGKILL under load) | Nginx fails over to the standby slot; the container restarts |
| 2. Model file corrupted | `corrupt-model` | `/reload` refuses (422) and the current model keeps serving; the cache is repaired once MLflow is back |
| 3. MLflow goes down | `registry-partition` (iptables) | The container restarts from its cached model |
| 4. Data stream cut off | `redis-partition` | Live predictions continue from an in-memory window; `/health` and an alert report the outage |
| 5. CPU saturated | `cpu` (stress-ng, 70 s) | Availability and p99 hold; no requests are dropped |
| 6. Container hits OOM | `oom` (768 MB limit) | Killed, restarted and serving again within 30 s |

- **When it runs:** nine scenarios gate every release, which takes about 20 minutes. The full set runs weekly.
- **How issues are tracked:** a failure opens a GitHub issue, and a later run that passes closes it.
- **Design flaw it found:** under 2 s of latency to Redis, 7.5% of requests failed. The fix was to serve from an in-memory window.
- **Exercises run by hand** (`docs/ops/resilience-exercises.md`) cover what the suite can't safely inject:
  - Losing the GPU mid-training: the job failed cleanly and the GPU instance was cleaned up.
  - A 35-minute outage of the ops instance, which hosts Redis, MLflow and monitoring: production kept answering throughout, and the data archive refilled itself.

**What remains:**
- the recorded demo video
- the final README, report and screenshots (issue #92)

## Link(s) to Commits

This is a solo project. All 340 commits are by me.

**Area of depth (chaos engineering):**
- [31511f1](https://github.com/siyer5_ncstate/crypto-watch/commit/31511f18aef9abfb5b533292d82772f7834cbb4a): the chaos suite runner, k6 load, and scenarios 1, 5, 6, 7 and the breaking point.
- [63fcffb](https://github.com/siyer5_ncstate/crypto-watch/commit/63fcffb23d5e59467dc917a8c37938e3cd1c0ff6): scenarios 2, 3, 4 and 8–11, and the release-gate and weekly groups.
- [06f6c29](https://github.com/siyer5_ncstate/crypto-watch/commit/06f6c292100536726e4fee3167fbf8d97ecd8cb6): serving through a Redis outage from memory, a design change driven by a chaos finding.
- [ab8dec1](https://github.com/siyer5_ncstate/crypto-watch/commit/ab8dec18d27d1bcdc8aa82f68eac8fd0755acd2d): `disk-full` keeps the disk full until staging is restored.
- [a061de1](https://github.com/siyer5_ncstate/crypto-watch/commit/a061de1482aca8f0043c8cf7d8a8c9fe829437d6): a passing chaos run closes the issues it shows fixed.
- [4de99f7](https://github.com/siyer5_ncstate/crypto-watch/commit/4de99f75321e7774ff27ddb34726513e1657857b): the resilience exercises (GPU loss, ops-instance outage).

**Code stream:**
- [284e116](https://github.com/siyer5_ncstate/crypto-watch/commit/284e116b959f2b829c8a96c8a18efd1b371658c6): `ci-code.yml`.
- [c136540](https://github.com/siyer5_ncstate/crypto-watch/commit/c13654064162c1591981b7be88a05516ccc8d491): the blue/green deploy playbook.
- [39e47a0](https://github.com/siyer5_ncstate/crypto-watch/commit/39e47a04fdfc36f589a54382ea11d11ae1b661b5): `cd-code.yml`.

**Model stream:**
- [c24d0aa](https://github.com/siyer5_ncstate/crypto-watch/commit/c24d0aac157a67aca3d0031e73a03b789814ab69): `/reload` hot swap.
- [44716cb](https://github.com/siyer5_ncstate/crypto-watch/commit/44716cb4731e276ee39f5e896891b8529674a944): the shadow test.
- [e345adc](https://github.com/siyer5_ncstate/crypto-watch/commit/e345adc70900820e679648412171dc474b6771c6): `cd-model.yml`, promoting to production.
- [28a6d06](https://github.com/siyer5_ncstate/crypto-watch/commit/28a6d060db2612d008598355a4dcc6de90d57390): the KS gate calibrated from measured noise.
- [90a0540](https://github.com/siyer5_ncstate/crypto-watch/commit/90a0540cffb4e441266578bca87134cfcf8e0f66): seed ensembles.
- [7d9ee52](https://github.com/siyer5_ncstate/crypto-watch/commit/7d9ee52beab0c06ffcb88d479fd3a23d0f3755b4): the shadow test always compares against production's current model.

**Monitoring:**
- [3e179a9](https://github.com/siyer5_ncstate/crypto-watch/commit/3e179a92f7e2daf9b8ccc40e5993afddba47a97b): the drift alert and drift-triggered retraining.

## Blockers

There are no current blockers. Three class-environment constraints were worked around earlier:
- GitHub-hosted runners are disabled for the organization, so CI runs on self-hosted runners on AWS.
- The organization's Actions artifact storage quota was exhausted, so no workflow uses artifacts. Reports go to job summaries, and models go to MLflow and S3.
- Third-party services aren't allowed, so coverage is reported inside GitHub and every service is self-hosted on AWS.

## Project Modifications

1. **A failed KS test no longer blocks the model on its own.** In the proposal's figure, a failed KS test leads straight to "Block". A better model is expected to shift the output distribution, so a hard cutoff would block real improvements.
   - I measured how much equivalent retrains differ, and set the threshold (0.6) and a macro-F1 margin (0.07) from that.
   - A candidate beyond the threshold now gets an automatic review instead: class balance, the amount of training data, and a head-to-head on recent hours. It is then accepted or rejected with no person involved.
2. **The model is an ensemble of PyTorch LSTMs, not a single LSTM.** Training produces a 5-member seed ensemble. This reduces the training noise that the KS threshold has to allow for.

Everything else in the proposal holds as written.

## Beyond the Proposal

Nothing in the proposal changed because of the work below. It extends the proposal, and each item lists what I built and what it showed.

**Five more chaos scenarios, plus a capacity test.** The six proposed failure modes left out the shared services, deploys, disk space and the model gates themselves.

| Added failure mode | Scenario | What the system does |
|---|---|---|
| Slow or lossy network to the shared services | `network` (2 s added latency to the ops instance, then 20% packet loss) | Predictions keep being served from the in-memory feature window; availability and p99 hold |
| A broken release | `broken-release` (deploys an image that isn't the API, with the real playbook) | The deploy fails its health checks, the live slot never changes, and availability holds |
| The disk fills up | `disk-full` (fills the disk so `/reload` can't write the model) | `/reload` refuses (422) and serving goes on; once space is freed, `/reload` works within 30 s |
| A bad model reaches the pipeline | `bad-model` (an untrained model sent through the real training code) | The evaluation gate refuses to register it; registered by force, the KS test blocks it (about 0.8 against 0.6); no alias moves |
| The host reboots | `reboot` (reboots the staging host) | Live `/predict` works again within 5 minutes and both slots come back, with nobody doing anything |
| Capacity | `breaking-point` (load stepped up from 5 to 160 `/predict` per second) | Reports the highest rate one t3.small serves within the SLOs |

What they found:
- **The network scenario found a design flaw.** On its first run, 7.5% of requests failed under 2 s of latency, and under packet loss p99 reached 4.4 s against the 200 ms SLO. Every prediction was reading the feature window from Redis, even though the window only changes once an hour. The API now keeps the window in memory and refreshes it in the background every 10 s, and the scenario passes. The same change means production rides through a Redis outage.
- **Automation:** nine scenarios gate every release (about 20 minutes), and the full set runs weekly. A failure opens an issue, and a later passing run closes it.

**Two resilience exercises run by hand** (`docs/ops/resilience-exercises.md`). Each covers a failure the suite can't safely inject. I wrote down the expected result before running each one.
- **GPU instance terminated mid-training:**
  - The job failed and the clean-up ran.
  - Nothing was registered, and no instance was left running.
  - The next run succeeded.
  - GitHub took 10 minutes to declare the runner lost, and nothing retries the run. A lost GPU costs that day's model and nothing else.
- **Ops instance stopped for 35 minutes** (Redis, MLflow, the streamer, Prometheus and Grafana). An external probe hit production every 30 s:
  - `/predict` returned 200 on every probe.
  - `/health` reported the store unavailable but the features still fresh, and returned to normal within seconds of the restart.
  - Redis came back from its append-only file with nothing lost.
  - The first streamer run refilled the archive about 2 minutes after the start.
  - Monitoring went down with the instance, so no alert could fire.
  - The data showed that production tolerates an ops outage of 15 to 75 minutes, depending on when in the hour it starts.

**A bitemporal archive and a point-in-time feature store.**
- The streamer polls CoinGecko every 5 minutes, which comes to about 8,700 of the 10,000 calls a month the plan allows. Each value goes to an append-only Parquet archive in S3, with the time it was received.
- A revised value is stored as a new revision and never overwritten.
- Any training set, backtest or past feature window can therefore be rebuilt exactly as it was known at a given time (`--as-of`).
- Training reads from this offline store, and serving reads the same features from Redis. Parity tests keep the two identical.
- This is what lets the drift job rebuild the production model's exact training data, so drift is measured against what the model actually saw.

**On-demand GPU training.**
- Scheduled retraining launches a g4dn.xlarge (one T4) from CI as a one-job runner, trains, and terminates the instance whatever the outcome. It costs about $0.53 an hour, a few tens of cents per run.
- Cost guardrails: a shutdown scheduled 2 hours after boot, a 15-minute launch timeout, and one run at a time.
- For this model size the GPU is a DevOps exercise, not a speed-up: five members train in about 1.5 minutes on CPU. Serving stays on CPU, because an always-on GPU host would cost about $380 a month.

**Measuring training noise, which drove the KS change above.**
- `model.ks_noise` trains equivalent models on identical data, changing only the seed:
  - Single models differed by up to 0.81 KS and 0.11 macro-F1 from the seed alone.
  - Five-member ensembles cut that to 0.53 and 0.06.
  - Ten members didn't help further.
- The thresholds come from those numbers: 0.6 KS and a 0.07 macro-F1 margin.
- Average quality is unchanged: macro-F1 is about 0.44, against persistence's 0.37.

**Drift-triggered retraining.**
- Every hour, the last 168 hours of features are compared with the production model's exact training data, using a KS test per feature.
- Thresholds are measured from the archive: the 95th percentile of each week against its prior 60 days.
- A feature must stay over its threshold for 6 consecutive hours before `FeatureDrift` fires. `monitor.yml` then starts retraining, at most once per 24 hours.

**Shadow-test refinements**, from running the model stream for real:
- **Candidate queue.** The shadow test needs at least 24 hours, but retraining is daily. Without a queue, each retrain would restart the shadow test and nothing would ever reach production. Retrains now queue behind an undecided candidate. Version 13 queued behind version 12, and version 12 went on to become the first fully automatic promotion.
- **What the shadow test judges.** Version 10, the first ensemble, failed the original live KS check (0.84) while making the same decision as production in every hour: averaging smooths the probabilities, so their shape differs even when every decision is the same. The shadow test now judges errors, latency and class share, and reports agreement and KS without gating on them.
- **The same control for the whole window.** Version 12's window turned out to contain hours compared against two different production models. Staging now follows production's current model every hour, and hours scored against an earlier production model are left out (v1.8.1).

**Public access through CloudFront.**
- Production's port 80 accepts only CloudFront's addresses and the project's own machines. CloudFront's free plan adds HTTPS, DDoS protection and WAF rate limiting (1,000 requests per 5 minutes per IP) for $0 a month.
- A load balancer with WAF would have cost about $30–35 a month, and adds no redundancy with only one instance.
- The API sends `Cache-Control: no-store`, so cached forecasts are never served stale.
