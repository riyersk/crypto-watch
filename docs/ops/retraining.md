# Retraining pipeline

`.github/workflows/ct-model.yml` retrains the model and, if the new version is good enough, deploys it to staging by moving the `staging` alias in the MLflow registry (see [mlflow.md](mlflow.md)). `cd-model.yml` then takes it to production ([below](#after-staging-cd-modelyml)).

```
trigger ──► train (train.yml) ──► evaluation gate ──► registered version N
                                       │ fail                │
                                       ▼                     ▼
                                    blocked        KS test vs @production ──► staging → N
                                                          │ beyond training noise   ▲
                                                          ▼                         │ pass
                                                   automatic review ────────────────┘
                                                          │ fail
                                                          ▼
                                                  rejected (production unchanged)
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

1. **Train** (`train.yml`): trains a seed ensemble ([below](#training-noise-and-the-ensemble)) on the raw archive as of now, logs the run to MLflow (parameters, metrics with baselines, data lineage, git commit, model file) and writes the results to the job summary.
2. **Evaluation gate**: the model must beat every baseline (always flat, persistence) on test macro-F1 over the same test period. If it does, it's registered as a new version of `crypto-watch-regime`, tagged `evaluation=passed`. If not, nothing is registered and the pipeline stops as **blocked**.
3. **KS test** (`model.validate`): the candidate and the `production` model each predict the last week of hours, and for each regime the two distributions of predicted probability are compared with a two-sample Kolmogorov-Smirnov test (0 means identical behavior, 1 completely different). If every regime's statistic is **below 0.6**, the difference is within training noise ([measured](#training-noise-and-the-thresholds)): the candidate behaves like production with more data, and passes. With no `production` model yet (the first run), the test is skipped.
4. **Automatic review**, when the KS difference is beyond training noise. A better model is supposed to behave differently, and a broken one does too; KS can't tell which, so the review does. All of:
   - **class share:** no regime predicted for more than 90% of the last week's hours, unless production's share of that regime is within 10 points (the shadow test's rule)
   - **training data:** at least 95% as many training examples as production (much less points to an archive or feature problem)
   - **head-to-head:** on the candidate's test hours that neither model trained on (from the start of production's own test split, so not its validation hours either), the candidate's macro-F1 beats persistence's and is at most **0.07** below production's (the measured noise between equivalent models), with at least 48 such hours

   Pass: `accepted_after_review`. Fail: `rejected`, the aliases don't change, and the run fails; production keeps its model, which is safe. Rejections only need a person when they keep happening, which `ProductionModelStale` catches ([monitoring.md](monitoring.md#alerts)).
5. **Promote to staging**: on pass, skip or acceptance, `staging` moves to the new version, which deploys it to the staging environment, unless staging holds a candidate whose way to production isn't decided yet ([queue](#one-candidate-at-a-time)).

Every outcome is recorded on the model version as tags and in the run's job summary. Nothing goes to GitHub artifacts.

| Tag | Values |
|---|---|
| `evaluation` | `passed` (only passing versions are registered) |
| `ks_test` | `passed`, `accepted_after_review`, `rejected`, `skipped` |
| `ks_max_statistic`, `ks_threshold`, `ks_hours`, `ks_vs_production_version` | the KS comparison |
| `review_failed` | the review checks that failed, comma-separated (empty when it passed) |
| `review_hours`, `review_candidate_macro_f1`, `review_production_macro_f1`, `review_persistence_macro_f1` | the head-to-head |
| `queued` | the candidate it waited behind; `staging` didn't move |

### One candidate at a time

Retraining is daily, but a shadow test needs at least 24 hours (and `SHADOW_HOURS`, 72 by default) before it's decided. If each retrain replaced the candidate on staging, the shadow test would restart every day and nothing would reach production. So a version that passes validation while staging holds an **undecided** candidate (not production, its staging check and shadow test haven't failed, and it has no promotion result yet) is tagged `queued` with that candidate's version, and `staging` stays. The run succeeds; its summary says it was queued.

Once the candidate is decided (promoted, rolled back, or failed its staging check or shadow test), the next retrain becomes the candidate as usual. Queued versions aren't revisited: the next retrain is trained on fresher data anyway.

`cd-model`'s staging check runs after every successful `ct-model`, so it first asks MLflow whether staging's version still needs one (`model.cd needs-check`): a queued run didn't move staging, and checking the candidate again would restart its shadow window. A check started by hand (`--field action=check-staging`) always runs.

The summary shows KS statistics but no p-values: consecutive hours are strongly correlated, so 168 hourly samples carry far less information than a KS test assumes, and its p-values would be misleadingly small.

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
   - how the candidate's behaviour differs from the champion's (how often it picks the same regime, and the per-regime KS statistic between their probabilities) is **reported, not judged** ([why](#what-the-shadow-test-judges))

   Fewer recorded hours than the window (an outage) means it waits and tries again next hour. Result: tags `shadow_test`, `shadow_hours`, `shadow_left_out_hours`, `shadow_superseded_hours`, `shadow_median_ms`, `shadow_slowest_ms`, `shadow_latency_ratio`, `shadow_max_share`, `shadow_agreement` and `shadow_max_ks` (both for information), `shadow_vs_production_version`. The records are then deleted.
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
| `SHADOW_MAX_KS` | ignored by images from v1.8.0 (KS is only reported); images before that still judge KS with it |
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

### The champion is always production's current model

Staging resolves both aliases when it reloads, but `production` can move while a candidate is in its shadow test: the pipeline promotes, or someone promotes or rolls back by hand. Version 12's window had two champions that way: version 3 until the v1.8.0 deploy reloaded staging, then version 10, which had been promoted by hand hours earlier.

So before scoring each new hour, staging asks MLflow which version `@production` points to and, if it moved, loads that version as its champion (under the same lock as `/reload`; if MLflow can't be asked, the current champion stays and recording goes on). And the evaluation judges every hour against one control: hours scored against an earlier champion are left out, like disturbed ones, and counted in `shadow_superseded_hours`; the window waits for replacements. The current champion is the one in the newest record (`app.checks evaluate --champion` overrides it).

### What the shadow test judges

The shadow test judges what only live conditions can show: that the candidate scores every hour without errors, is fast enough next to the champion on the same host, and isn't stuck on one regime where the champion isn't. It reports, but doesn't judge, how the candidate's behaviour differs from the champion's.

It used to judge that too: per-regime KS below a limit, as planned in the proposal, when the offline KS test was a hard block and "different from production" meant "not deployed". The live check was the same rule a second time, on live data. #61 changed the offline rule: a difference beyond training noise now goes to a review that can show, with labelled hours, that a different model is at least as good. Live, after a day or three, there are almost no labelled outcomes, so a difference can't be called better or worse; judging it there could only penalise being different, which is what the review had just stopped doing.

Version 10, the first ensemble, showed the cost. Against version 3, a single model, it failed on KS (bearish 0.84 over 25 hours) while **both predicted flat in every one of those hours**: an ensemble's averaged probabilities are smoother than one model's, so their shape differs even when every decision is the same. It was promoted by hand (`promotion_detail` on the version). Judging decision agreement instead was considered and dropped: in a quiet market, where the champion says flat every hour, a model that always says flat agrees 100%, so agreement can't tell a working model from a useless one either.

What a live check could still catch that nothing earlier does is training/serving skew: the candidate behaving differently live than it did offline on the same hours (a feature mismatch, a bad artifact). That compares the candidate with itself, not with production; it isn't built.

### Testing a version again

A version that failed or passed its shadow test is decided: its tags record the result, and the shadow test won't record it again. To run it through again (after changing the checks, say):

1. **Forget its results in MLflow** (from your Mac, with the tunnel and `pipeline` login from the next section): `uv run python -m model.cd reset --version 7`. It removes only the pipeline's tags (`staging_check*`, `shadow_*`, `promotion*`, `withdrawn`).
2. **Let the shadow test record it again**, on the ops instance:

   ```bash
   set -a; . /etc/crypto-watch/archive.env; set +a
   PW=${REDIS_URL#redis://:}; PW=${PW%@*}
   redis-cli --no-auth-warning -a "$PW" srem crypto-watch:shadow:bitcoin:decided crypto-watch-regime/7
   unset PW
   ```

3. **Start it again**: `gh workflow run cd-model.yml --field action=check-staging`. The window starts from this staging check.

### Withdrawing a candidate

A candidate on staging blocks later retrains until it's decided: they're queued behind it ([one candidate at a time](#one-candidate-at-a-time)). To give up on it instead (it was trained before a change you want in production, say), withdraw it, from your Mac with the tunnel and `pipeline` login from the next section:

```bash
uv run python -m model.cd withdraw --version 7
```

It refuses unless staging points to that version and it isn't production. It tags the version `withdrawn=<time>` and points `staging` back at production's version. With staging equal to production there's no undecided candidate, so:

- the hourly run does nothing
- staging keeps serving the withdrawn version until the next reload
- the next version that passes validation becomes the candidate, and `cd-model` checks it as usual

To get there sooner, run `gh workflow run ct-model.yml --field device=cpu` (five members train in about a minute and a half on CPU). `model.cd reset` removes the `withdrawn` tag along with the pipeline's other tags.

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

## Training noise and the ensemble

Two models trained on the same data with the same code still differ, from the random seed alone: initial weights, batch order, and the epoch early stopping keeps. The KS test can only flag a difference beyond that, so `model.ks_noise` measures it: it trains several models on exactly the same data (one `--as-of`), changing only the seeds, and compares every pair on the hours `model.validate` scores.

Measured 2026-11-10 with data as of 02:00 UTC (1,458 training examples; macOS, CPU):

| Between equivalent models | 1 member (8 models) | **5 members** (6 models) | 10 members (6 models) |
|---|---|---|---|
| KS, worst regime per pair: median | 0.58 | 0.24 | 0.30 |
| KS, worst regime per pair: 95th percentile | 0.80 | 0.48 | 0.46 |
| KS, worst regime per pair: largest | 0.81 | 0.53 | 0.48 |
| Test macro-F1 difference: largest | 0.11 | 0.06 | 0.07 |
| Test macro-F1: mean (range) | 0.44 (0.41–0.52) | 0.44 (0.40–0.47) | 0.45 (0.41–0.47) |

**A single model is dominated by its seed.** Two seeds on the same data differed by up to 0.81 in KS, more than any retrain on new data, and by up to 0.11 in test macro-F1. Gates calibrated to that would let nearly anything through. (Versions 3 and 4 differed by only 0.29 because they shared seed 42, which every retrain uses; but that only hides the noise, it doesn't remove it.)

**So the model is an ensemble.** `model.train --ensemble 5` trains five members with seeds 42 to 46, each with its own early stopping, and the model predicts their average probability (`model.lstm.RegimeEnsemble`). That removes most of the noise; ten members removed no more (the median even rose, within what 15 pairs can resolve), because what's left is shared by all members: the same training data and the same validation hours for early stopping. Average quality is unchanged, about 0.44 against persistence's 0.37. Five members train in about a minute on CPU (the 30 trainings for the measurement took 7 minutes), and scoring stays a few milliseconds at most, far inside the 200 ms SLO.

The full measurements are in `monitoring/ks_noise.json` (5 members, the one in use), `monitoring/ks_noise_single_model.json` and `monitoring/ks_noise_10_members.json`.

## Training noise and the thresholds

From the 5-member measurement, by one rule: the largest difference between equivalent models, plus a margin.

| Setting | Value | From |
|---|---|---|
| KS threshold (`model.validate --threshold`) | **0.6** | largest pair 0.53, plus 0.05, rounded up to 0.05 |
| Macro-F1 margin of the head-to-head (`--f1-margin`) | **0.07** | largest difference 0.063, rounded up to 0.01 |

Above the KS threshold a candidate isn't rejected, only reviewed, so the threshold mostly decides how often the review runs; the macro-F1 margin decides acceptance. For scale, chaos scenario 10's untrained model differs from production by about 0.8 in KS, and its macro-F1 is far below persistence's.

**Measure again** when the model (architecture, size, members), the features, or the amount of training data change substantially (a doubling, say), and set both values from the new result:

```bash
uv run python -m model.ks_noise --as-of <a recent hour> --models 6 --ensemble 5 \
    --output monitoring/ks_noise.json
```

It prints the table and suggested values; record the measurement and the choice here.

### Rolling out ensembles

An image that can load ensemble artifacts must serve staging and production before a retrain produces one: older images only read single-model artifacts. `train.yml` therefore trains `vars.TRAIN_ENSEMBLE` members, default **1**: a single model, saved in the original format that every image loads. Once a release with ensemble loading (v1.6.0) is in production:

```bash
gh variable set TRAIN_ENSEMBLE --body 5
```

The first ensemble differs from the single-model production by about a single model's seed noise, so it will usually go to the review rather than pass on KS; that's what the review is for.
