# Resilience exercises: shared infrastructure (#101)

Two failures the automated chaos suite ([chaos.md](chaos.md)) can't inject, because they affect production or cost a GPU launch. Each was run once by hand, with the expected result written down first. Times are UTC.

## 1. GPU instance lost partway through training

**Plan.** Start `train.yml` on a GPU with `register=true` (so "nothing registered" means something), wait until the `Train` step is running, terminate the instance from the AWS CLI, then check what's left and that the next run works.

**Expected.**

- The training job fails mid-step; the `terminate GPU instance` job still runs (`if: always()`), and terminating an instance that's already gone is harmless.
- Nothing is registered in MLflow: the run is logged only after training finishes.
- No GPU instance is left running (the launcher's hard cap, `GPU_MAX_MINUTES`, is the backstop if the clean-up job itself failed).
- The killed instance's one-job runner disappears from GitHub, or shows offline until GitHub removes it.
- The next run succeeds.

**What happened** (2026-11-12, run [43236118706](https://github.com/siyer5_ncstate/crypto-watch/actions/runs/43236118706)).

A first attempt finished training before the instance could be terminated (the AWS CLI wasn't logged in yet), so it registered a model version as an ordinary run would; `train.yml` on its own never moves an alias, so that version sits unused. The second attempt used a loop that waited for the `Train` step and terminated the instance within seconds:

| Time (UTC) | Event |
|---|---|
| 14:20 | Run started; `launch GPU runner` took 1 m 57 s |
| 14:22:17 | `train on gpu` started (dependencies, CUDA PyTorch, the archive from S3) |
| 14:23:17 | `Train` started; the instance was terminated a few seconds later |
| 14:33:17 | GitHub failed the job: "The self-hosted runner lost communication with the server" |
| 14:33 | `terminate GPU instance` ran anyway (`if: always()`), 4 s, harmless on an instance already gone |

| Check | Expected | Observed |
|---|---|---|
| Training job | Fails mid-step | Failed after **10 minutes**: GitHub only notices a vanished self-hosted runner when it stops answering |
| Clean-up | Runs regardless | Ran |
| MLflow | Nothing registered | Nothing: no MLflow run or version in the log |
| Instances | None left | None pending, running or stopping 5 minutes later |
| Runner registrations | Removed or offline | Removed: only `crypto-watch-ci` remains |
| Next run | Succeeds | Succeeded: [43239810883](https://github.com/siyer5_ncstate/crypto-watch/actions/runs/43239810883), all three jobs, with `register=false` |

**Findings.**

- **Losing the GPU costs that run's model, nothing else.** Production keeps its model, staging's candidate is untouched, and a half-trained model can't be registered because a run is logged only after training finishes.
- **The workflow takes 10 minutes to fail**, not seconds: that's how long GitHub waits before declaring a self-hosted runner lost. The instance itself was already gone (and no longer billed); only the job's status lagged.
- **Nothing retries.** A scheduled retrain is simply skipped until the next day's. For a drift-triggered retrain that's worse: `monitor.yml` won't trigger another within 24 hours of the last one started, so a needed retrain can wait up to a day.
- **What a production setup would add:** retry once automatically (on CPU if no GPU is available; this model trains in about a minute and a half on CPU), and checkpoints for long trainings so a lost instance resumes instead of restarting. Both are essential before using spot instances, which AWS can reclaim at two minutes' notice.

## 2. Ops instance outage

**Plan.** Stop the ops instance (Redis, the streamer, MLflow, Prometheus, Grafana and every timer on it) for 30 minutes, then start it, while a probe records production's `/health` and `/predict` every 30 seconds from outside.

**Expected.**

| | During the outage | After the restart |
|---|---|---|
| Production `/predict` | **Keeps answering** from the feature window it holds in memory, until that window is older than 75 minutes after its hour closed. A 30-minute outage should show no failed request. | Unchanged |
| Production `/health` | `features: fresh`, `store: unavailable` (`online_store_up` 0) | `store: ok` within about 10 seconds of Redis answering (the window refresh) |
| Models | Served from each host's local cache; MLflow isn't needed to keep serving | |
| Monitoring | **Down with the instance**: Prometheus, Grafana and alerting are on it, so no alert can fire about the outage itself | Back; the outage shows as a gap |
| Raw archive | No polling | The streamer's next run fetches the last day of 5-minute data, filling the gap; those rows carry the restart time as `received_at`, which is correct for point-in-time reads |
| Prediction log | Production can't record while Redis is unreachable | Records the newest hour; an hour boundary lost entirely in the outage is a one-hour gap |
| Shadow test (staging's candidate) | Staging can't record | Lost hours don't count toward the 24 usable hours, so the evaluation waits that many hours longer |
| Timers (accuracy, drift, follow total, backups, dispatch on the CI runner) | Ops timers don't run; `cd-model`'s hourly runs fail to reach MLflow, harmlessly | Next run catches up (`Persistent=false`: missed runs aren't replayed) |
| Redis contents | | Reloaded from the append-only file: shadow records, prediction log and the follow total intact |

**Measured.** Time from the stop to the first failure seen from outside (expected: none), and from the start to everything being back: Redis reachable from production, fresh features from a new streamer run, MLflow answering, Prometheus scraping.

**What happened** (2026-11-12). A probe on a laptop sent `POST /predict` and `GET /health` to production through the public entry point ([cloudfront.md](cloudfront.md)) every 30 seconds.

| Time (UTC) | Event |
|---|---|
| 16:22:34 | Last streamer run before the outage (the 16:00 window was already in Redis) |
| 16:24:56 | Baseline on the ops instance: no failed units, append-only file on, 88 prediction-log entries, follow total through 16:00, MLflow and Prometheus up |
| 16:25:23 | Ops instance stopped |
| 16:25:54 | First probe during the outage: `predict=200 features=fresh store=unavailable` |
| 16:25–17:00 | Grafana and Prometheus unreachable: the SSH tunnels were refused (Grafana) or timed out (Prometheus) |
| 17:00:42 | Start requested (35 minutes after the stop) |
| 17:00:53 | Instance running (11 s) |
| 17:01:10 | SSH answering (28 s) |
| ≤17:01:24 | Production `/health` back to `store=ok` |
| 17:01:28 | Check on the ops instance: no failed units, Redis loaded from the append-only file, 88 prediction-log entries and the follow total exactly as before, MLflow 200, Prometheus ready |
| 17:02:34 | First streamer run after boot: archived the last day of 5-minute data (288 points, through 17:00), filling the gap, and stored the 17:00 window |
| after 17:02 | Production recorded the 17:00 prediction: the log runs 15:00, 16:00, 17:00 with no gap |

| Check | Expected | Observed |
|---|---|---|
| Production `/predict` | 200 throughout | **200 on every probe**; no user-visible failure |
| Production `/health` | `fresh`, `store: unavailable` | Exactly that from the first probe after the stop until the restart |
| Recovery of the store | Within seconds of Redis | `store=ok` by the first probe after the instance was running |
| Monitoring | Down with the instance | Down: no alert could fire about the outage |
| Redis contents | Intact | Identical before and after (88 entries, the same follow total) |
| Services after boot | All start by themselves | No failed units; MLflow and Prometheus up within 35 s of the start request. **But MLflow came back degraded**, which these checks missed (below) |
| Raw archive | Gap filled by the next streamer run | Filled 1 min 52 s after the start request; the recovered rows carry the restart time as `received_at`, so point-in-time reads during the outage correctly don't see them |
| Prediction log | At most a one-hour gap | No gap: the 17:00 window arrived while still fresh |

The probe has two gaps with no lines at all (16:32–16:36 and 16:47–16:52). Each request had a 5-second timeout, so those minutes were the laptop sleeping or offline, not the service; the probes either side of each gap succeeded.

**Findings.**

- **No user saw the outage.** Production kept answering from the feature window it holds in memory, and switched back to Redis on its own seconds after the instance returned.
- **How long that lasts depends on when in the hour the outage starts.** Production serves a window until it's 75 minutes past the hour it describes. Here the 16:00 window had been written before the stop, so it stayed fresh until about 17:15 and the outage ended with 15 minutes to spare. An outage starting just before the streamer writes the new hour (around HH:01) leaves only the previous hour's window, which goes stale about 14 minutes later. So the ops instance can be down for **between about 15 and 75 minutes** before live predictions fail.
- **Monitoring fails with the thing it monitors.** Prometheus, Grafana and alerting all run on the ops instance, so the outage itself raised no alert. It's visible afterwards as a gap.
- **Nothing was lost.** Redis's append-only file brought back the prediction log, the shadow records and the follow total intact, every service started by itself, and the streamer's first run refilled the archive from CoinGecko's last day of 5-minute data. An outage longer than a day would lose 5-minute detail older than that; hourly bars would still be refilled.
- **MLflow came back degraded, and nothing noticed for 8 hours.** From 17:01:40, 12 seconds after boot, MLflow's background job runner (huey consumers for GenAI features this project doesn't use) failed to open its queue database and was relaunched every few seconds: about 8,700 failures by 01:30. The unit was `active`, `/health` answered 200, so every check above passed. By the evening its API calls took over 10 seconds, most likely because the churn starved the one web worker and the burstable instance of CPU: the v1.8.2 release gate's chaos run (00:56 UTC) failed when staging couldn't re-download its model after `corrupt-model`, which left staging with no cached model and no model loaded, and the drift job failed at 01:13 with the same timeout. Production was unaffected (it serves from its own cache). Restarting MLflow didn't stop the failures; the fix turns the job runner off entirely (`MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` in `crypto-watch-mlflow.service`). Lessons: a liveness check (`/health`) isn't a readiness check, and the chaos suite found what the exercise's own checks missed. Two follow-ups: MLflow is now probed every minute with a real API call (an alias lookup), alerting when it fails or is slow (`MLflowUnavailable`, `MLflowSlow`, [monitoring.md](monitoring.md#alerts)); and the API's `/health` returns 503 when no model is loaded, so a container like staging's that evening is marked unhealthy instead of reporting `ok`.

## What the production design would change

Both exercises confirm the design behaves as documented; the findings are about what one machine and one runner can't do. The production design (the report, #92) would change:

| Finding | Production design |
|---|---|
| A lost GPU costs that run, and a drift-triggered retrain waits up to a day | Retry automatically once, on CPU if no GPU is available; checkpoint long trainings so a lost instance resumes; both before using spot instances |
| GitHub takes 10 minutes to fail a job whose runner vanished | Acceptable for training; for anything time-sensitive, a job-level timeout or a heartbeat check |
| Live predictions survive an ops outage of 15 to 75 minutes, depending on the hour | Redis as a managed service with a replica and automatic failover (ElastiCache across two availability zones), so the feature store isn't one machine; optionally serve the persistence baseline, flagged, when features go stale instead of a 503 |
| Monitoring and alerting go down with the ops instance | Monitoring on separate infrastructure (managed Prometheus and Grafana) with an external uptime check that alerts when the monitoring itself stops reporting |
| MLflow, the streamer and the archive share the ops instance | MLflow on a managed database (RDS Multi-AZ) with artifacts in S3; the streamer as a scheduled container task; nothing user-facing depending on a single instance |
