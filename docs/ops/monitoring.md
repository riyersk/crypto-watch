# Monitoring: Prometheus and Grafana on the ops instance

Prometheus on the ops instance scrapes `/metrics` on staging and production every 15 seconds and evaluates the alert rules. Grafana shows one dashboard for both environments. Neither is public: Prometheus is reachable only from the ops instance itself and the CI runner (which reads alerts for the drift check, #89), and Grafana only through an SSH tunnel.

| Piece | Where | From the repo |
|---|---|---|
| Prometheus 3.5.3 (long-term support) | `crypto-watch-prometheus.service`, port 9090, data in `/var/lib/prometheus`, 15 days | `monitoring/prometheus/prometheus.yml`, `rules/*.yml`, `ops/systemd/crypto-watch-prometheus.service` |
| Scrape targets | `/etc/prometheus/crypto-watch-targets.yml` (the hosts' private IPs; not in the repo) | |
| Grafana (from Grafana's apt repository, held at the installed version) | `grafana-server.service`, `127.0.0.1:3000` | data source and dashboard: `monitoring/grafana/`; settings: `ops/systemd/grafana-server.service.d/crypto-watch.conf` |
| node_exporter 1.9.1 | `node-exporter.service`, `127.0.0.1:9100`: the ops instance's CPU, memory and disk, plus metrics files in `/var/lib/node_exporter/textfile` | `ops/systemd/node-exporter.service` |
| Delayed accuracy, and the page's follow total | `crypto-watch-accuracy.timer`, hourly at :10 | `model/accuracy.py`, `model/follow.py`, `ops/systemd/crypto-watch-accuracy.*` |
| MLflow readiness | `crypto-watch-mlflow-probe.timer`, every minute: resolves `@production` through MLflow's API with the `reader` account and times it (MLflow's own `/health` only says the web server is up) | `model/mlflow_probe.py`, `ops/systemd/crypto-watch-mlflow-probe.*` |
| Input drift | `crypto-watch-drift.timer`, hourly at :12; settings in `/etc/crypto-watch/monitoring.env` (root only) | `model/drift.py`, `monitoring/drift_thresholds.json`, `ops/systemd/crypto-watch-drift.*` |
| Retraining on drift | `monitor.yml` on the CI runner, started hourly at :52 by a timer there ([ci-runner.md](ci-runner.md#scheduled-workflows)) | `.github/workflows/monitor.yml` |

Memory is capped (Prometheus 512 MB, Grafana 384 MB, node_exporter 64 MB) so the 4 GB instance keeps room for the streamer, Redis and MLflow.

## What the API exposes

`/metrics` on each host (only to the VPC: Nginx refuses everyone else):

| Metric | Meaning |
|---|---|
| `http_requests_total{method, route, status}`, `http_request_duration_seconds` | Requests and latency per route |
| `app_info{version, commit}` | The running code: release (`v1.3.0`, or `sha-<commit>` for a branch build) and commit |
| `model_info{role, version, registry_version}`, `model_loaded_timestamp_seconds{role}` | The model each role serves (`serving`; on staging also `champion`) |
| `model_reloads_total{result}` | `/reload` calls: `reloaded`, `unchanged`, `rejected` |
| `features_age_seconds`, `features_available` | Age of the newest hour the API has (it keeps the window in memory, refreshed from Redis every 10 s); 1/0 for whether it has a window |
| `online_store_up` | 1 when the API's last read from Redis worked. While it's 0 the API serves the window in memory until it's stale |
| `shadow_records_total{result}`, `shadow_model_errors_total{role}`, `shadow_last_bar_timestamp_seconds` | The shadow test, staging only |
| `prediction_log_records_total{result}` | The prediction log, production only (below) |

Prometheus adds `env` (`staging` or `production`) from the targets file.

## Delayed accuracy

A prediction for hour H says what the price does from H to H+6, so it can be judged 6 hours later. Production logs the served model's prediction for each completed hour (`app/predictions.py`, switched on by `RECORD_PREDICTIONS=true`, which Ansible sets on production only) in a Redis stream, one entry per hour, keeping 14 days. Like the shadow records, the log isn't archived: any prediction can be recreated offline from MLflow and the raw archive.

Each hour, `model.accuracy` on the ops instance labels every logged hour whose outcome is known, with the training label code, and computes over the last 7 days of resolved hours:

- the model's **macro-F1** (accuracy alone is misleading: always predicting "flat" is right about 80% of the time)
- the **persistence** baseline's macro-F1 on the same hours (the regime of the last 6 hours repeats), the baseline the evaluation gate also uses

It writes them to a file node_exporter serves, so they reach Prometheus with the ops instance's own metrics (job `ops`):

| Metric | Meaning |
|---|---|
| `crypto_watch_macro_f1{predictor}` | `model` and `persistence`, last 7 days of resolved hours |
| `crypto_watch_resolved_hours` | Resolved hours in the window (168 when there's a full week) |
| `crypto_watch_logged_predictions`, `crypto_watch_failed_predictions` | Entries in the log; hours where the model failed to score |
| `crypto_watch_newest_resolved_timestamp_seconds`, `crypto_watch_accuracy_last_run_timestamp_seconds` | Newest resolved hour; when the job last ran |

The numbers start meaning something once there are a few days of resolved hours: the alert below waits for 72.

### The page's "If you had followed Crypto Watch" total

Right after the accuracy job, the same unit runs `model.follow`. It replays a simple rule over production's predictions, starting from the first one ever logged (2026-11-09 01:00 UTC):

- start in cash
- at the first prediction and every 6 hours after, buy Bitcoin on bullish, sell on bearish, and do nothing on flat
- pay 0.1% on each trade

Hourly prices come from the raw archive. The result is one Redis key, `crypto-watch:follow:bitcoin`, which holds:

- the start
- the newest hour included
- the value
- whether it's in Bitcoin
- the number of checks and trades

The API serves it at `/follow`, on production only. The page shows only the number and its start, so the rule and the fee are documented here and in the README. It's an illustration, not a trading strategy: past results don't predict future ones.

Each run continues from the stored total, so the log's 14-day retention doesn't matter while the job runs. Checking every 6 hours gives each call the 6 hours it's about. Running hourly gives the same total as one run over everything, and a test checks that.

- **If the job stops for more than 14 days**, the checks in the missing stretch find no prediction and keep the position.
- **Deleting the key** restarts the total from the oldest prediction still in the log.

## Input drift and retraining

Each hour, `model.drift` on the ops instance compares the last 168 hours of features with the production model's **training data**, feature by feature (two-sample KS). The training data is rebuilt exactly from the production version's MLflow run: its `data.as_of` (the archive as it was) and the bars it used. That's why the job reads MLflow, with the read-only `reader` account.

**Thresholds are measured, not guessed.** `model.drift_thresholds` goes through the archive day by day, compares each week of features with the 60 days before it, and sets each feature's threshold at the 95th percentile of those statistics: a live week over it differs from the training data more than 95% of the archive's weeks differed from their recent past. The result, with how it was measured, is committed in `monitoring/drift_thresholds.json`. Measure again (and commit) as the archive grows:

```bash
aws s3 sync s3://crypto-watch-457663127228/raw data/raw --only-show-errors
uv run python -m model.drift_thresholds --raw-root data/raw
```

**Sustained, then retrain.** A feature has to stay over its threshold for 6 consecutive hours (the job counts them; a production change starts the count again) before `FeatureDrift` fires. Then `monitor.yml`, hourly on the CI runner, sees the alert in Prometheus and sends `drift-detected` to `ct-model.yml`, unless retraining already started in the last 24 hours. It uses the run's own short-lived token; no GitHub token is stored on the ops instance. Its job summary says what it decided.

| Metric | Meaning |
|---|---|
| `crypto_watch_feature_drift_ks{feature}`, `crypto_watch_feature_drift_threshold{feature}` | KS statistic vs the training data, and the threshold (after any demo scaling) |
| `crypto_watch_feature_drift_hours{feature}`, `crypto_watch_drift_required_hours` | Consecutive hours over, and how many fire the alert |
| `crypto_watch_drift_reference_info{registry_version}` | Which production model's training data is the reference |
| `crypto_watch_drift_last_run_timestamp_seconds` | When the job last ran |

### Injecting drift for the demo

Real drift takes days to build. To show the loop in minutes, scale every threshold down and require one hour, on the ops instance:

```bash
sudo sed -i -e 's/^DRIFT_THRESHOLD_SCALE=.*/DRIFT_THRESHOLD_SCALE=0.01/' \
  -e 's/^DRIFT_REQUIRED_HOURS=.*/DRIFT_REQUIRED_HOURS=1/' /etc/crypto-watch/monitoring.env
sudo systemctl start crypto-watch-drift.service
```

`FeatureDrift` fires within a minute (Prometheus scrapes, then evaluates); then run `gh workflow run monitor.yml` from your Mac (or wait for :52) and watch `ct-model` start. Put the settings back right after:

```bash
sudo sed -i -e 's/^DRIFT_THRESHOLD_SCALE=.*/DRIFT_THRESHOLD_SCALE=1/' \
  -e 's/^DRIFT_REQUIRED_HOURS=.*/DRIFT_REQUIRED_HOURS=6/' /etc/crypto-watch/monitoring.env
sudo systemctl start crypto-watch-drift.service
```

The live data isn't touched: the injection makes the detector more sensitive, which the demo should say.

## Alerts

`monitoring/prometheus/rules/crypto-watch.yml`. They show in Prometheus (`/alerts`) and Grafana; nothing sends notifications.

| Alert | Fires when |
|---|---|
| `TargetDown` | `/metrics` unreachable for 5 minutes |
| `NoModelLoaded` | The API is up but serves no model, for 5 minutes |
| `FeaturesStale` | The newest stored hour is over 75 minutes old (live `/predict` refuses), for 5 minutes |
| `OnlineStoreUnreachable` | The API can't read Redis, for 5 minutes (users notice nothing until the window in memory goes stale) |
| `FeaturesUnavailable` | The API has no window at all, for 10 minutes |
| `HighErrorRate` | Over 5% of requests are 5xx, for 10 minutes |
| `HighLatencyP99` | `/predict` p99 over 200 ms (the SLO), for 10 minutes |
| `ShadowTestErrors` | The candidate failed to score in the last hour |
| `ShadowTestStalled` | The shadow test hasn't recorded an hour in 3 hours |
| `ModelBelowBaseline` | The model's 7-day macro-F1 is below persistence's, with at least 72 resolved hours, for 24 hours |
| `AccuracyJobStale` | The delayed-accuracy job hasn't run in 3 hours |
| `PredictionLogStalled` | No production prediction has resolved in 12 hours |
| `MLflowUnavailable` | Resolving `@production` through MLflow's API has failed for 5 minutes (hosts keep serving their cached models; `/reload`, promotion, retraining and drift fail) |
| `MLflowSlow` | MLflow answers, but takes over 3 seconds, for 10 minutes (clients time out at 10) |
| `MLflowProbeStale` | The MLflow probe hasn't run in 10 minutes |
| `OpsMemoryLow`, `OpsDiskLow` | The ops instance has under 10% memory or 15% disk free, for 10 minutes |
| `FeatureDrift` | A feature has been over its drift threshold for 6 consecutive hours; starts retraining |
| `DriftJobStale` | The input-drift job hasn't run in 3 hours |
| `ProductionModelStale` | The production model was registered over 7 days ago: every retrain since was rejected, or retraining stopped. From the drift job's `crypto_watch_production_model_created_timestamp_seconds` ([retraining.md](retraining.md)) |

CI checks the config and rules with `promtool` (same version as here) on every PR.

## Setup

On your Mac unless a step says otherwise, with the AWS profile from [aws.md](aws.md) for step 1.

1. **Let the CI runner reach Prometheus** (for #89). Nothing else is opened; the hosts already admit the ops instance on port 80 ([hosts.md](hosts.md)).

   ```bash
   export AWS_PROFILE=crypto-watch AWS_DEFAULT_REGION=us-east-1 AWS_PAGER=""
   OPS_SG=$(aws ec2 describe-instances --filters "Name=ip-address,Values=52.207.57.127" \
     --query 'Reservations[0].Instances[0].SecurityGroups[0].GroupId' --output text)
   CI_SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=crypto-watch-ci \
     --query 'SecurityGroups[0].GroupId' --output text)
   aws ec2 authorize-security-group-ingress --group-id "$OPS_SG" \
     --ip-permissions "IpProtocol=tcp,FromPort=9090,ToPort=9090,UserIdGroupPairs=[{GroupId=$CI_SG,Description=Prometheus from CI runner}]"
   ```

2. **Update the code on the ops instance** (`ssh crypto-ops`):

   ```bash
   cd /opt/crypto-watch && git pull
   ```

3. **Install Prometheus** (on the ops instance). The checksum is verified before anything is installed.

   ```bash
   PROM_VERSION=3.5.3
   cd /tmp
   curl -fsSLO "https://github.com/prometheus/prometheus/releases/download/v$PROM_VERSION/prometheus-$PROM_VERSION.linux-amd64.tar.gz"
   curl -fsSLO "https://github.com/prometheus/prometheus/releases/download/v$PROM_VERSION/sha256sums.txt"
   grep " prometheus-$PROM_VERSION.linux-amd64.tar.gz$" sha256sums.txt | sha256sum -c - &&
     tar xzf "prometheus-$PROM_VERSION.linux-amd64.tar.gz"
   sudo install -m 755 "prometheus-$PROM_VERSION.linux-amd64/prometheus" "prometheus-$PROM_VERSION.linux-amd64/promtool" /usr/local/bin/
   sudo useradd --system --no-create-home --shell /usr/sbin/nologin prometheus
   sudo install -d -o prometheus -g prometheus /var/lib/prometheus
   sudo install -d /etc/prometheus
   prometheus --version
   ```

   Expect `sha256sum` to print `OK` (the tarball is only extracted if it does) and the version to be 3.5.3. If a download fails, the check finds nothing to compare: run that `curl` again on its own to see the error.

4. **Write the targets** (on your Mac). The addresses come from the repository variables the pipelines use:

   ```bash
   STAGING=$(gh variable get STAGING_PRIVATE_IP)
   PRODUCTION=$(gh variable get PRODUCTION_PRIVATE_IP)
   printf -- '- targets: ["%s:80"]\n  labels: {env: staging}\n- targets: ["%s:80"]\n  labels: {env: production}\n' \
     "$STAGING" "$PRODUCTION" | ssh crypto-ops 'sudo tee /etc/prometheus/crypto-watch-targets.yml'
   ```

5. **Start Prometheus** (on the ops instance):

   ```bash
   promtool check config /opt/crypto-watch/monitoring/prometheus/prometheus.yml
   sudo cp /opt/crypto-watch/ops/systemd/crypto-watch-prometheus.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now crypto-watch-prometheus
   sleep 20
   curl -s localhost:9090/api/v1/targets | python3 -c 'import json, sys; [print(t["labels"].get("env", t["labels"]["job"]), t["health"], t["lastError"]) for t in json.load(sys.stdin)["data"]["activeTargets"]]'
   ```

   Expect `SUCCESS` from `promtool`, then `staging up`, `production up` and `prometheus up`.

6. **Install Grafana** (on the ops instance), from Grafana's signed apt repository, then hold it so `apt upgrade` doesn't move it:

   ```bash
   sudo mkdir -p /etc/apt/keyrings
   curl -fsSL https://apt.grafana.com/gpg.key | gpg --dearmor | sudo tee /etc/apt/keyrings/grafana.gpg >/dev/null
   echo "deb [signed-by=/etc/apt/keyrings/grafana.gpg] https://apt.grafana.com stable main" | sudo tee /etc/apt/sources.list.d/grafana.list
   sudo apt-get update && sudo apt-get install -y grafana
   sudo apt-mark hold grafana
   dpkg-query -W grafana
   sudo install -d /etc/systemd/system/grafana-server.service.d
   sudo cp /opt/crypto-watch/ops/systemd/grafana-server.service.d/crypto-watch.conf /etc/systemd/system/grafana-server.service.d/
   sudo systemctl daemon-reload
   sudo systemctl enable --now grafana-server
   ```

   Note the version `dpkg-query` prints; that's the one installed.

7. **Set the Grafana admin password** (on the ops instance). Generate one in your password manager; `read -s` takes it without showing it or saving it in your history.

   ```bash
   cd /
   read -s GF_PW
   sudo -u grafana grafana cli --homepath /usr/share/grafana --config /etc/grafana/grafana.ini admin reset-admin-password "$GF_PW"
   unset GF_PW
   cd ~
   ```

   It runs from `/` because Grafana reads the current folder at start, and the `grafana` user can't read your home folder. Expect "Admin password changed successfully".

8. **Turn on the `/metrics` restriction on the hosts** (on your Mac). Nginx then serves `/metrics` only to the VPC:

   ```bash
   gh workflow run configure-env.yml --field environment=staging
   gh workflow run configure-env.yml --field environment=production
   ```

   Then from your Mac, `curl -s -o /dev/null -w '%{http_code}\n' http://<staging public IP>/metrics` prints `403`, while step 5's target check on the ops instance still shows both `up`. The production run also sets `RECORD_PREDICTIONS=true`; production starts logging once it runs a release with #88.

9. **Install node_exporter** (on the ops instance), checksum first as for Prometheus:

   ```bash
   NE_VERSION=1.9.1
   cd /tmp
   curl -fSLO "https://github.com/prometheus/node_exporter/releases/download/v$NE_VERSION/node_exporter-$NE_VERSION.linux-amd64.tar.gz"
   curl -fSL -o node_exporter-sha256sums.txt "https://github.com/prometheus/node_exporter/releases/download/v$NE_VERSION/sha256sums.txt"
   grep " node_exporter-$NE_VERSION.linux-amd64.tar.gz$" node_exporter-sha256sums.txt | sha256sum -c - &&
     tar xzf "node_exporter-$NE_VERSION.linux-amd64.tar.gz"
   sudo install -m 755 "node_exporter-$NE_VERSION.linux-amd64/node_exporter" /usr/local/bin/
   sudo useradd --system --no-create-home --shell /usr/sbin/nologin node_exporter
   sudo install -d -o ubuntu -g node_exporter -m 750 /var/lib/node_exporter/textfile
   sudo chmod 755 /var/lib/node_exporter
   sudo cp /opt/crypto-watch/ops/systemd/node-exporter.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now node-exporter
   curl -s localhost:9100/metrics | grep -c '^node_'
   ```

   Expect `OK`, then a count in the hundreds. The textfile folder is writable by `ubuntu` (the accuracy job) and readable by node_exporter.

10. **Start the delayed-accuracy job** (on the ops instance):

    ```bash
    cd /opt/crypto-watch
    sudo cp ops/systemd/crypto-watch-accuracy.service ops/systemd/crypto-watch-accuracy.timer /etc/systemd/system/
    sudo systemctl daemon-reload
    sudo systemctl enable --now crypto-watch-accuracy.timer
    sudo systemctl start crypto-watch-accuracy.service
    journalctl -u crypto-watch-accuracy.service -n 3 --no-pager
    cat /var/lib/node_exporter/textfile/crypto_watch_accuracy.prom
    ```

    The last log line is the follow total, for example `{"start": "2026-11-09T01:00:00+00:00", "through": ..., "value": 1.0123, ...}`.

    Until production logs predictions, the log line shows `"logged": 0` and the file has no `crypto_watch_macro_f1` yet.

11. **Reload Prometheus** for the new scrape job and rules (on the ops instance):

    ```bash
    promtool check config /opt/crypto-watch/monitoring/prometheus/prometheus.yml
    sudo systemctl reload crypto-watch-prometheus
    ```

    Step 5's target check now lists `ops up` too.

12. **Give the drift job MLflow's `reader` account** (on the ops instance). The password is in your password manager (from the MLflow setup); `read -s` takes it without showing it. The file is root-only; systemd reads it for the job.

    ```bash
    read -s READER_PW
    sudo install -m 600 /dev/null /etc/crypto-watch/monitoring.env
    printf 'MLFLOW_TRACKING_URI=http://127.0.0.1:5000\nMLFLOW_TRACKING_USERNAME=reader\nMLFLOW_TRACKING_PASSWORD=%s\nDRIFT_THRESHOLD_SCALE=1\nDRIFT_REQUIRED_HOURS=6\n' "$READER_PW" \
      | sudo tee /etc/crypto-watch/monitoring.env >/dev/null
    unset READER_PW
    sudo ls -l /etc/crypto-watch/monitoring.env
    ```

    Expect `-rw-------` and owner `root`.

13. **Start the drift job** (on the ops instance):

    ```bash
    cd /opt/crypto-watch
    sudo install -o ubuntu -g ubuntu -m 644 /dev/null /var/lib/crypto-watch/drift-state.json
    sudo cp ops/systemd/crypto-watch-drift.service ops/systemd/crypto-watch-drift.timer /etc/systemd/system/
    sudo systemctl daemon-reload
    sudo systemctl enable --now crypto-watch-drift.timer
    sudo systemctl start crypto-watch-drift.service
    journalctl -u crypto-watch-drift.service -n 3 --no-pager
    ```

    The state file (consecutive hours over each threshold) is created for `ubuntu`, which the job runs as; `/var/lib/crypto-watch` itself belongs to root. The log's JSON line names the reference model (`crypto-watch-regime/3`, or whichever is in production), each feature's statistic and threshold, and `"drifting": []` unless something already drifts.

14. **Reload Prometheus** for the drift rules: `sudo systemctl reload crypto-watch-prometheus`.

15. **Start the MLflow probe** (on the ops instance). It uses step 12's `reader` account:

    ```bash
    cd /opt/crypto-watch
    sudo cp ops/systemd/crypto-watch-mlflow-probe.service ops/systemd/crypto-watch-mlflow-probe.timer /etc/systemd/system/
    sudo systemctl daemon-reload
    sudo systemctl enable --now crypto-watch-mlflow-probe.timer
    sudo systemctl start crypto-watch-mlflow-probe.service
    journalctl -u crypto-watch-mlflow-probe.service -n 2 --no-pager
    cat /var/lib/node_exporter/textfile/crypto_watch_mlflow.prom
    sudo systemctl reload crypto-watch-prometheus
    ```

    The log line is `{"up": true, "seconds": 0.0..., "version": "12", "error": null}`. A run costs about a second of CPU a minute.

`monitor.yml` needs nothing set up beyond the timers in [ci-runner.md](ci-runner.md#scheduled-workflows); it reaches Prometheus through step 1's rule.

## Using it

**Grafana**: open a tunnel and leave it running, then browse to <http://localhost:3000> and log in as `admin`. The dashboard is under Dashboards → crypto-watch.

```bash
ssh -N -L 3000:127.0.0.1:3000 crypto-ops
```

**Prometheus** (alerts, ad-hoc queries): `ssh -N -L 9090:127.0.0.1:9090 crypto-ops`, then <http://localhost:9090/alerts>.

The dashboard's panels, top to bottom: the code and model each environment serves and staging's champion; feature age; request rate; 5xx share; `/predict` p50 and p99; feature age over time; reloads; the shadow test's recorded hours and errors; scrape status. An environment selector at the top filters every panel.

## Changing things

- **Rules or scrape config:** edit `monitoring/prometheus/`, merge, then on the ops instance `cd /opt/crypto-watch && git pull && sudo systemctl reload crypto-watch-prometheus`.
- **Dashboard:** edit `monitoring/grafana/build_dashboard.py` and run it to regenerate the JSON (CI fails if they disagree), merge, then `git pull` on the ops instance; Grafana rereads the folder within a minute. Edits in the Grafana UI aren't saved.
- **New host address:** rewrite the targets file (step 4); Prometheus picks it up without a restart.
