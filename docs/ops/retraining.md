# Retraining pipeline

`.github/workflows/ct-model.yml` retrains the model and, if the new version is good enough, deploys it to staging by moving the `staging` alias in the MLflow registry (see [mlflow.md](mlflow.md)). `cd-model.yml` then takes it to production ([below](#after-staging-cd-modelyml)).

```
trigger ──► train (train.yml) ──► evaluation gate ──► registered version N
                                       │ fail                │
                                       ▼                     ▼
                                    blocked        KS test vs @production ──► staging → N
                                                          │ fail
                                                          ▼
                                                       blocked
```

## Triggers

| Trigger | When | Device |
|---|---|---|
| Schedule (a timer on the CI runner, [ci-runner.md](ci-runner.md#scheduled-workflows)) | Daily at 07:23 UTC | GPU |
| `repository_dispatch` with type `drift-detected` | The drift alert fires (Week 4) | GPU |
| Manual | `gh workflow run ct-model.yml [--field device=cpu]` | Your choice |

Only one retraining runs at a time; later triggers wait.

The drift alert (or you) triggers a run through the GitHub API, with a token that can write to the repository's contents:

```bash
gh api repos/siyer5_ncstate/crypto-watch/dispatches -f event_type=drift-detected
```

## Steps

1. **Train** (`train.yml`): trains on the raw archive as of now, logs the run to MLflow (parameters, metrics with baselines, data lineage, git commit, model file) and writes the results to the job summary.
2. **Evaluation gate**: the model must beat every baseline (always flat, persistence) on test macro-F1 over the same test period. If it does, it's registered as a new version of `crypto-watch-regime`, tagged `evaluation=passed`. If not, nothing is registered and the pipeline stops as **blocked**.
3. **KS test** (`model.validate`): the candidate and the `production` model each predict the last week of hours, and for each regime the two distributions of predicted probability are compared with a two-sample Kolmogorov-Smirnov test. A statistic of 0 means identical behavior and 1 means completely different. The candidate passes if every regime's statistic is **below 0.3**. This catches a retrained model that would behave very differently from what's serving, which a person should look at before it's deployed. With no `production` model yet (the first run), the test is skipped.
4. **Promote to staging**: on pass or skip, `staging` moves to the new version, which deploys it to the staging environment. On failure, the aliases don't change and the run fails as **blocked**.

Every outcome is recorded on the model version as tags (`evaluation`, `ks_test`, `ks_max_statistic`, `ks_vs_production_version`) and in the run's job summary. Nothing goes to GitHub artifacts.

## After staging: `cd-model.yml`

`.github/workflows/cd-model.yml` takes the candidate from `staging` to `production`. The checks run on the hosts, inside the app's own image (`app/checks.py`, sent over SSH by `ops/cd-model/`), so they use the serving code and the hosts' access to MLflow and Redis; nothing new is opened to CI.

```
ct-model moves staging ──► reload staging ──► health check on production's code
                                                   │ fail              │ pass
                                                   ▼                   ▼
                                              blocked       shadow test (72 hours)
                                                                       │
                     hourly: window complete? ──► evaluate ──► fail ──► blocked
                                                     │ pass
                                                     ▼
                            production → N, reload ──► /health shows N within 30 s?
                                                           │ no
                                                           ▼
                                             production → previous, reload (rolled back)
```

1. **Reload staging** (when `ct-model.yml` succeeds, i.e. it moved `staging`): `POST /reload` on staging's live slot, which then serves the candidate and loads the current production model as its champion.
2. **Model health check**, in a fresh container of **production's** image, the code that would serve the candidate after promotion. It must: load from the registry and pass the load-time sanity check, be the expected version, take the online store's feature columns and window length (`schema`), give valid probabilities on the live window (`outputs`), score a window the same alone, in a batch and twice (`parity`; parity of the features themselves, online vs offline, is the feature store's tests), and stay within p99 latency (200 ms, the SLO) and memory (600 MB of the container's 768 MB). Result: tag `staging_check` (`passed` or `failed`, plus `staging_check_failed` naming the checks).
3. **Shadow test**: staging records both models' predictions every hour ([redis.md](redis.md#shadow-test-records)); `/metrics` on staging shows `shadow_records_total` (by result), `shadow_model_errors_total` (by model) and `shadow_last_bar_timestamp_seconds`. An hourly run reads the candidate's tags from MLflow and does nothing until the window (72 hours after the staging check) has passed. Then it evaluates the records on staging. Pass needs all of:
   - no hour where the candidate failed to score
   - latency: the challenger's median at most 1.5 times the champion's, hour by hour (ignored when the challenger's median is under 20 ms), and within 200 ms unless the champion wasn't either (one scoring an hour can't estimate a p99; the p99 of real requests is the chaos suite's and the `HighLatencyP99` alert's job)
   - no regime predicted for more than 90% of hours
   - for each regime, KS statistic against the champion's predictions below 0.5 (looser than the offline 0.3: 72 pairs is a small sample); skipped when there's no production model yet

   Fewer recorded hours than the window (an outage) means it waits and tries again next hour. Result: tags `shadow_test`, `shadow_hours`, `shadow_left_out_hours`, `shadow_median_ms`, `shadow_slowest_ms`, `shadow_latency_ratio`, `shadow_max_share`, `shadow_max_ks`, `shadow_vs_production_version`. The records are then deleted.
4. **Promotion** on pass: `production` moves to the candidate, production's live slot reloads, and `/health` must report the new version within 30 seconds. Otherwise `production` moves back to the previous version and production reloads it. Result: tag `promotion` (`promoted`, `rolled_back` or `rollback_failed`).

On any failure the run fails and production is unchanged. Each step's results are in its job summary.

| Trigger | Runs |
|---|---|
| `ct-model.yml` completes successfully | steps 1 and 2 |
| Hourly at :41 (a timer on the CI runner) | steps 3 and 4, when due |
| `gh workflow run cd-model.yml --field action=check-staging` | steps 1 and 2, e.g. after moving `staging` by hand |
| `gh workflow run cd-model.yml` | the hourly step now |

**Limits** are repository variables, so a demo can use a short window without a code change:

| Variable | Default |
|---|---|
| `SHADOW_HOURS` | 72 |
| `SHADOW_P99_MS` (the shadow test's limit on the median; the name is kept so existing settings still apply), `HEALTH_P99_MS` | 200 |
| `SHADOW_MAX_SHARE` | 0.9 |
| `SHADOW_MAX_KS` | 0.5 |
| `SHADOW_MIN_STAT_HOURS` | 24 |
| `SHADOW_SHARE_MARGIN` | 0.1 |
| `SHADOW_DISTURBED_FACTOR` | 3 |
| `SHADOW_LATENCY_RATIO` | 1.5 |
| `HEALTH_MAX_MEMORY_MB` | 600 |

```bash
gh variable set SHADOW_HOURS --body 24     # demo: the shortest window that decides
gh variable delete SHADOW_HOURS            # back to 72
```

For a demo, put the candidate on staging the day before: a promotion needs at least 24 hours of shadow data (below).

The hourly run checks the window against the time of the staging check, so a shorter window applies to the candidate already on staging too.

**Enough data before deciding.** The class-share and KS checks need 24 hours (`SHADOW_MIN_STAT_HOURS`) to mean anything: with 4 pairs a KS statistic can only be 0, 0.25, 0.5, 0.75 or 1, and one regime for every hour is ordinary. So a candidate is only decided once it has `SHADOW_HOURS` recorded hours **and** at least 24; until then the evaluation says `waiting`, nothing is tagged or deleted, the shadow test keeps recording, and the next hourly run tries again. A shorter `SHADOW_HOURS` therefore can't make a promotion faster than 24 hours.

**The champion is the control group.** Both models are scored in the same process, on the same input, moments apart, so a problem with the host (a saturated CPU, swapping, an unreachable dependency, a chaos run) hits both, while a problem with the model hits only the challenger. So nobody has to announce an incident:

- An hour where the champion failed, or took more than 3 times its own median (`SHADOW_DISTURBED_FACTOR`), was a bad hour for the host. It's **left out entirely**: it neither counts toward the window nor gets judged, and the summary says how many were.
- An hour where only the challenger failed counts against it.
- Latency is the challenger's median compared with the champion's, hour by hour, so a slow host makes both slow and the ratio stays near 1.
- Without a champion (the very first production model) there's no control, and the absolute limits apply. Class share also compares with the champion: a candidate fails only if its most-predicted regime is above 90% **and** more than 10 points (`SHADOW_SHARE_MARGIN`) above the champion's share of it, since being as one-sided as the model already serving isn't a regression.

### Testing a version again

A version that failed or passed its shadow test is decided: its tags record the result, and the shadow test won't record it again. To run it through again (after changing the checks, say):

1. **Forget its results in MLflow** (from your Mac, with the tunnel and `pipeline` login from the next section): `uv run python -m model.cd reset --version 7`. It removes only the pipeline's tags (`staging_check*`, `shadow_*`, `promotion*`).
2. **Let the shadow test record it again**, on the ops instance:

   ```bash
   set -a; . /etc/crypto-watch/archive.env; set +a
   PW=${REDIS_URL#redis://:}; PW=${PW%@*}
   redis-cli --no-auth-warning -a "$PW" srem crypto-watch:shadow:bitcoin:decided crypto-watch-regime/7
   unset PW
   ```

3. **Start it again**: `gh workflow run cd-model.yml --field action=check-staging`. The window starts from this staging check.

### Promoting or rolling back by hand

The pipeline is the normal path. By hand, `model.promote` moves the alias from your Mac, through an SSH tunnel to MLflow, using the `pipeline` account (its password is in your password manager, from the MLflow setup). Then reload production so it serves the new version ([deploy.md](deploy.md#swapping-the-model-without-a-deploy)).

1. **Terminal 1: open the tunnel** and leave it running. It prints nothing; `Ctrl-C` closes it when you're done.

   ```bash
   ssh -N -L 5001:127.0.0.1:5000 crypto-ops
   ```

2. **Terminal 2: point MLflow at the tunnel and log in.** `read -s` reads the password without showing it or saving it in your shell history; paste it and press Enter.

   ```bash
   cd ~/Documents/Courses/NCSU/csc519-devops/crypto-watch
   export MLFLOW_TRACKING_URI=http://localhost:5001 MLFLOW_TRACKING_USERNAME=pipeline
   read -s MLFLOW_TRACKING_PASSWORD && export MLFLOW_TRACKING_PASSWORD
   ```

3. **Promote** (still in terminal 2):

   ```bash
   uv run python -m model.promote                # production -> the staging version
   ```

   It prints the change, e.g. `production: version 3 -> version 4`, and the command to roll back. To serve a specific version instead, for example to roll back:

   ```bash
   uv run python -m model.promote --version 3
   ```

The variables last until you close terminal 2. Production serves the new version once it reloads:

```bash
ssh crypto-prod 'curl -s -X POST -H "Authorization: Bearer $(sudo sed -n "s/^RELOAD_TOKEN=//p" /etc/crypto-watch/app.env)" localhost/reload; echo'
```

**Testing the KS path.** The first pipeline run skips the KS test because there's no production model. To see a real comparison, promote that first version with step 3, then run the pipeline again: `gh workflow run ct-model.yml --field device=cpu`.

## Choosing the threshold

0.3 is a starting point. Two models trained on overlapping data usually differ by much less; a statistic above 0.3 on any regime means a large share of hours would get noticeably different probabilities. Watch the `ks_max_statistic` tags as versions accumulate and adjust with `model.validate --threshold` (in the workflow) if it blocks good models or passes surprising ones.
