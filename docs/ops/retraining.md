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

Moving `production` follows the staging checks (health check and shadow test, Week 3). Until those exist, promote by hand once you're satisfied with the staging version:

```bash
# with the SSH tunnel open and the admin or pipeline account
MLFLOW_TRACKING_URI=http://localhost:5001 MLFLOW_TRACKING_USERNAME=pipeline MLFLOW_TRACKING_PASSWORD=... \
  uv run python -c "
from mlflow import MlflowClient
c = MlflowClient(); v = c.get_registered_model('crypto-watch-regime').aliases['staging']
c.set_registered_model_alias('crypto-watch-regime', 'production', v); print('production ->', v)"
```

Rolling back is the same command with an older version number in place of `v`.

## Choosing the threshold

0.3 is a starting point. Two models trained on overlapping data usually differ by much less; a statistic above 0.3 on any regime means a large share of hours would get noticeably different probabilities. Watch the `ks_max_statistic` tags as versions accumulate and adjust with `model.validate --threshold` (in the workflow) if it blocks good models or passes surprising ones.
