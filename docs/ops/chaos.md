# Chaos suite

Faults injected into **staging** under load, each judged against the SLOs. Production and the shared services on the ops instance are never touched (the exercises that do touch them were run by hand: [resilience-exercises.md](resilience-exercises.md)).

| Piece | What it does |
|---|---|
| `chaos/run.py` | Runs scenarios on the CI runner: checks staging is ready, starts load and a probe, injects the fault, judges the result, **always restores staging**, writes results |
| `chaos/host.sh` | Runs on the staging host over SSH (`ops/cd-model/on-host.sh`, deploy key): status, the faults, restore. **Refuses to run unless the host serves `@staging`** |
| `chaos/k6/load.js` | Load with k6 (Docker image `grafana/k6:1.0.0`): live `/predict` at a fixed rate plus `/health`, through Nginx. A fixed arrival rate means a slow server can't hide behind fewer requests: requests k6 couldn't start in time are counted as dropped |
| Probe | A live `/predict` every quarter second from the runner, to time outages |
| `chaos/bad_model.py` | Scenario 10: the real training code with the training step sabotaged, checked against the model gates |
| `.github/workflows/chaos.yml` | Runs the suite on the CI runner: the **release gate** (called by `cd-code.yml`; its result is `main`'s required `chaos-suite` check), the **weekly** run (a timer on the CI runner), or by hand |

## Objectives

| | Objective | Measured by |
|---|---|---|
| Availability | at least 99.5% of requests succeed | k6 (`http_req_failed`) |
| Latency | `/predict` p99 under 200 ms | k6 |
| Failover | the longest outage a client sees is under 10 s | the probe |
| Recovery | a crashed or OOM-killed container serves again within 30 s | host status (restart count, `/health`) |
| Reboot | live `/predict` works again within 5 minutes of a host reboot | the probe |
| Model swap | `/reload` completes within 30 s | the `/reload` call |

## Scenarios

| # | Name | Fault | Passes when |
|---|---|---|---|
| 1 | `kill-live` | SIGKILL the live container's main process mid-load (a crash; `docker kill` would count as a deliberate stop and suppress the restart) | availability and failover objectives hold; the container is restarted and serving within 30 s (the recovery objective) |
| 5 | `cpu` | `stress-ng` on every CPU for 70 s of a 90 s load | availability and p99 hold; no request dropped |
| 6 | `oom` | Fill the live container's 768 MB memory limit, with its main process made the kernel's first choice to kill (as if the app itself leaked; otherwise the kernel would only kill the helper filling memory) | availability and failover hold; killed, restarted and serving within 30 s |
| 7 | `reboot` | Reboot the staging host | live `/predict` works again within 5 minutes, and both slots come back, with nobody doing anything |
| 2 | `corrupt-model` | Overwrite the live model's cached copy with garbage and block MLflow, then `POST /reload` | `/reload` refuses (422, "still serving"), live `/predict` keeps answering with the same model; once MLflow is back, `/reload` repairs the cache within 30 s |
| 3 | `registry-partition` | Block MLflow (`iptables`), restart the live container | it starts from its cached model and serves the same version; the standby slot covers the restart |
| 4 | `redis-partition` | Block Redis | live `/predict` keeps answering (200, within 1 s) from the window the API keeps in memory, `/health` reports Redis `unavailable` with features still fresh, and Redis shows as `ok` again within 60 s of being reachable |
| 8 | `network` | 2 s of added latency to the ops instance (`tc netem`), then 20% packet loss, each for 45 s of load | availability and p99 hold (see below) |
| 9 | `broken-release` | Deploy an image that isn't the API (`busybox`) to staging with the real playbook | the deploy fails its checks, the live slot never changes, availability holds; the live image is then deployed again to restore the standby slot |
| 10 | `bad-model` | Train with the training step replaced by an untrained model (random weights), through the real pipeline code | the evaluation gate refuses to register it; registered anyway (tagged `chaos`), the offline KS test against production blocks it; no alias moves; the forced version is deleted |
| 11 | `disk-full` | Delete the live model's cached copy, fill the disk and keep it full until restore, `POST /reload` | `/reload` refuses (422) because the model can't be written, serving goes on; with space again, `/reload` works within 30 s |
| | `breaking-point` | No fault: load in steps (5, 10, 20, 40, 80, 160 `/predict` per second, 45 s each) until a step misses the SLO | reports the highest rate one t3.small serves within the SLO |

| Group | Scenarios | When |
|---|---|---|
| `release` | 1, 5, 6, 2, 3, 4, 8, 9, 11 | every release and hotfix push (`cd-code.yml`), after staging is deployed; about 20 minutes; staging serves throughout |
| `weekly` | all of `release`, then 10, the breaking point and 7 | Sunday 08:17 UTC, from a timer on the CI runner ([ci-runner.md](ci-runner.md#scheduled-workflows)); the reboot takes staging down for minutes, so it's never in the release gate |

A failure fails the run; for the release gate that's `main`'s required `chaos-suite` check, so the release doesn't reach production. The release gate and the weekly run also open an issue (label `area: chaos`) with the results table. When a later run on the same branch passes every scenario that failed in such an issue, it closes the issue with a link to the passing run (`chaos/close_issues.py`). An issue whose failed scenarios that run didn't include stays open: a run of one scenario can't vouch for another.

**What to expect, and why:**

- **Failover goes to the previous release.** The standby slot is the one blue/green kept after the last deploy, so for a few seconds after the live container dies, users get the previous release's code (with the same model). That's the point of keeping it running; it's also why both slots must be healthy before scenarios 1 and 6 start.
- **A prediction in flight when the container dies is sent again.** By default Nginx retries a request on the standby slot only if it couldn't reach the live one, and never resends a POST that had already reached it, since a POST might change something. `/predict` changes nothing, so its location allows that too (`non_idempotent`); every other path keeps the default, `/reload` above all. Before this, the 1 to 4 predictions in flight at the kill failed, which by luck could push `kill-live` or `oom` just under 99.5% (#151: 4 of 722).
- **CPU credits.** A t3.small runs at full speed on CPU credits. Short stress tests are fine; repeated long ones can drain the credits and make later results look worse than they would be.
- **The reboot takes staging down.** Staging is one instance, so traffic stops until it's back. The test is that it comes back without a person. It runs weekly, not as a release gate.
- **The network scenario found a design flaw, now fixed.** Its first run: with 2 s of latency to the ops instance, 7.5% of requests failed and the slowest waited the full 10 s; with 20% packet loss, p99 was 4.4 s. Every live `/predict` read the window from Redis, though the window only changes once an hour. The API now keeps the window in memory and refreshes it in the background every 10 s (`app/live.py`), so requests never wait on Redis; if Redis is unreachable it keeps serving the last window until it's stale (75 minutes), then refuses with 503 as before. Scenario 4 changed with it: a Redis outage shorter than that is invisible to users, and `/health` and the `OnlineStoreUnreachable` alert say so.
- **The full disk leaves root its reserve.** It fills what non-root users can write (the app runs as uid 10001), so the system's own services keep running; the fill file is removed as soon as the scenario ends.
- **The bad model checks two of the three model gates.** The shadow test judges a candidate already on staging; a model the first two gates stop never gets there.

**Chaos and the shadow test.** Chaos on staging can run while a candidate is in its shadow window, and the suite doesn't announce itself: an announced drill would hide whether the shadow test copes with incidents nobody announced. The shadow test uses the champion as its control instead ([retraining.md](retraining.md#after-staging-cd-modelyml)): an hour where the champion failed or crawled was a bad hour for the host and is left out, and the challenger's latency is judged against the champion's in the same hour.

**Not tested, and why.** A corrupted feature window in Redis: staging and production read the same Redis key, so it can't be injected without affecting production (unit tests cover malformed windows). DNS failure: everything connects by private IP. Failures of the shared ops instance and of a GPU mid-training are exercises run by hand, not part of this suite.

## Running it

Once, after merging: `gh workflow run configure-env.yml --field environment=staging` installs `stress-ng` on staging.

```bash
gh workflow run chaos.yml                                         # the release gate's set
gh workflow run chaos.yml --field scenarios="kill-live oom"       # any scenarios
gh workflow run chaos.yml --field scenarios="weekly"              # everything
gh run watch
```

The run's summary has a table: each scenario, pass or fail, and each check with its numbers. Full results (k6 summaries, the probe, host status before and after) are written to `chaos/results/<time>/` on the runner.

Staging needs both slots running and healthy (true after any deploy, since blue/green keeps the previous slot) and fresh live features; otherwise the scenario fails at the start with the reason, without injecting anything.

## EC2 automatic recovery

If the hardware under an instance fails, AWS can restart the instance on healthy hardware. It's on by default for t3 instances (`AutoRecovery: default`). To confirm for both hosts:

```bash
aws ec2 describe-instances --filters "Name=tag:Name,Values=crypto-watch-staging,crypto-watch-production" \
  --query 'Reservations[].Instances[].[Tags[?Key==`Name`]|[0].Value, MaintenanceOptions.AutoRecovery]' --output text
```

Each line should end in `default`. Together with scenario 7 (everything comes back after a restart), that covers a failed host, apart from the minutes it takes.
