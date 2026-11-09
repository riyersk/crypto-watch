# Chaos suite

Faults injected into **staging** under load, each judged against the SLOs. Production and the shared services on the ops instance are never touched (the exercises that do touch them are run by hand, see the resilience exercises issue).

| Piece | What it does |
|---|---|
| `chaos/run.py` | Runs scenarios on the CI runner: checks staging is ready, starts load and a probe, injects the fault, judges the result, **always restores staging**, writes results |
| `chaos/host.sh` | Runs on the staging host over SSH (`ops/cd-model/on-host.sh`, deploy key): status, the faults, restore. **Refuses to run unless the host serves `@staging`** |
| `chaos/k6/load.js` | Load with k6 (Docker image `grafana/k6:1.0.0`): live `/predict` at a fixed rate plus `/health`, through Nginx. A fixed arrival rate means a slow server can't hide behind fewer requests: requests k6 couldn't start in time are counted as dropped |
| Probe | A live `/predict` every quarter second from the runner, to time outages |
| `.github/workflows/chaos.yml` | Runs the suite on the CI runner, by hand for now |

## Objectives

| | Objective | Measured by |
|---|---|---|
| Availability | at least 99.5% of requests succeed | k6 (`http_req_failed`) |
| Latency | `/predict` p99 under 200 ms | k6 |
| Failover | the longest outage a client sees is under 10 s | the probe |
| Recovery | a crashed or OOM-killed container serves again within 30 s | host status (restart count, `/health`) |
| Reboot | live `/predict` works again within 5 minutes of a host reboot | the probe |

## Scenarios

| # | Name | Fault | Passes when |
|---|---|---|---|
| 1 | `kill-live` | SIGKILL the live container's main process mid-load (a crash; `docker kill` would count as a deliberate stop and suppress the restart) | availability and failover objectives hold; the container is restarted and serving within 60 s |
| 5 | `cpu` | `stress-ng` on every CPU for 70 s of a 90 s load | availability and p99 hold; no request dropped |
| 6 | `oom` | Fill the live container's 768 MB memory limit, with its main process made the kernel's first choice to kill (as if the app itself leaked; otherwise the kernel would only kill the helper filling memory) | availability and failover hold; killed, restarted and serving within 30 s |
| 7 | `reboot` | Reboot the staging host | live `/predict` works again within 5 minutes, and both slots come back, with nobody doing anything |
| | `breaking-point` | No fault: load in steps (5, 10, 20, 40, 80, 160 `/predict` per second, 45 s each) until a step misses the SLO | reports the highest rate one t3.small serves within the SLO |

Scenarios 2, 3, 4 and 8 to 11 come with #91.

**What to expect, and why:**

- **Failover goes to the previous release.** The standby slot is the one blue/green kept after the last deploy, so for a few seconds after the live container dies, users get the previous release's code (with the same model). That's the point of keeping it running; it's also why both slots must be healthy before scenarios 1 and 6 start.
- **A request in flight when the container dies can fail.** Nginx retries a request on the standby slot only if it couldn't reach the live one; a `POST /predict` that had already reached the dying container isn't retried, because Nginx doesn't resend non-idempotent requests. The availability objective allows for those few.
- **CPU credits.** A t3.small runs at full speed on CPU credits. Short stress tests are fine; repeated long ones can drain the credits and make later results look worse than they would be.
- **The reboot takes staging down.** Staging is one instance, so traffic stops until it's back. The test is that it comes back without a person. It runs weekly, not as a release gate.

## Running it

Once, after merging: `gh workflow run configure-env.yml --field environment=staging` installs `stress-ng` on staging.

```bash
gh workflow run chaos.yml                                         # kill-live, cpu and oom
gh workflow run chaos.yml --field scenarios="reboot"
gh workflow run chaos.yml --field scenarios="breaking-point"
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
