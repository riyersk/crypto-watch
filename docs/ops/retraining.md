# Retraining pipeline

`.github/workflows/ct-model.yml` retrains the model and, if the new version is good enough, deploys it to staging by moving the `staging` alias in the MLflow registry (see [mlflow.md](mlflow.md)).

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
| Schedule | Daily at 07:23 UTC | GPU |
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

## After staging

Once a candidate is on staging, the **shadow test** runs by itself: every hour, staging scores the candidate and the production model on the same live window and records both results in Redis ([redis.md](redis.md#shadow-test-records)). Nothing from the candidate is served by this. `/metrics` on staging shows `shadow_records_total` (by result), `shadow_model_errors_total` (by model) and `shadow_last_bar_timestamp_seconds`.

Moving `production` follows the staging checks (health check and an evaluation of the shadow test, #69). Until those exist, promote by hand with `model.promote` once you're satisfied with the staging version. It runs on your Mac and talks to MLflow on the ops instance through an SSH tunnel, using the `pipeline` account (its password is in your password manager, from the MLflow setup).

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

The variables last until you close terminal 2. Services that load `models:/crypto-watch-regime@production` pick up the new version when they next start (or reload, Week 3).

**Testing the KS path.** The first pipeline run skips the KS test because there's no production model. To see a real comparison, promote that first version with step 3, then run the pipeline again: `gh workflow run ct-model.yml --field device=cpu`.

## Choosing the threshold

0.3 is a starting point. Two models trained on overlapping data usually differ by much less; a statistic above 0.3 on any regime means a large share of hours would get noticeably different probabilities. Watch the `ks_max_statistic` tags as versions accumulate and adjust with `model.validate --threshold` (in the workflow) if it blocks good models or passes surprising ones.
