# Monitoring: Prometheus and Grafana on the ops instance

Prometheus on the ops instance scrapes `/metrics` on staging and production every 15 seconds and evaluates the alert rules. Grafana shows one dashboard for both environments. Neither is public: Prometheus is reachable only from the ops instance itself and the CI runner (which reads alerts for the drift check, #89), and Grafana only through an SSH tunnel.

| Piece | Where | From the repo |
|---|---|---|
| Prometheus 3.5.3 (long-term support) | `crypto-watch-prometheus.service`, port 9090, data in `/var/lib/prometheus`, 15 days | `monitoring/prometheus/prometheus.yml`, `rules/*.yml`, `ops/systemd/crypto-watch-prometheus.service` |
| Scrape targets | `/etc/prometheus/crypto-watch-targets.yml` (the hosts' private IPs; not in the repo) | |
| Grafana (from Grafana's apt repository, held at the installed version) | `grafana-server.service`, `127.0.0.1:3000` | data source and dashboard: `monitoring/grafana/`; settings: `ops/systemd/grafana-server.service.d/crypto-watch.conf` |
| node_exporter 1.9.1 | `node-exporter.service`, `127.0.0.1:9100`: the ops instance's CPU, memory and disk, plus metrics files in `/var/lib/node_exporter/textfile` | `ops/systemd/node-exporter.service` |
| Delayed accuracy | `crypto-watch-accuracy.timer`, hourly at :10 | `model/accuracy.py`, `ops/systemd/crypto-watch-accuracy.*` |

Memory is capped (Prometheus 512 MB, Grafana 384 MB, node_exporter 64 MB) so the 4 GB instance keeps room for the streamer, Redis and MLflow.

## What the API exposes

`/metrics` on each host (only to the VPC: Nginx refuses everyone else):

| Metric | Meaning |
|---|---|
| `http_requests_total{method, route, status}`, `http_request_duration_seconds` | Requests and latency per route |
| `app_info{version, commit}` | The running code: release (`v1.3.0`, or `sha-<commit>` for a branch build) and commit |
| `model_info{role, version, registry_version}`, `model_loaded_timestamp_seconds{role}` | The model each role serves (`serving`; on staging also `champion`) |
| `model_reloads_total{result}` | `/reload` calls: `reloaded`, `unchanged`, `rejected` |
| `features_age_seconds`, `features_available` | Age of the newest hour in Redis, read at each scrape; 1/0 for whether Redis returned a window |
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

## Alerts

`monitoring/prometheus/rules/crypto-watch.yml`. They show in Prometheus (`/alerts`) and Grafana; nothing sends notifications.

| Alert | Fires when |
|---|---|
| `TargetDown` | `/metrics` unreachable for 5 minutes |
| `NoModelLoaded` | The API is up but serves no model, for 5 minutes |
| `FeaturesStale` | The newest stored hour is over 75 minutes old (live `/predict` refuses), for 5 minutes |
| `FeaturesUnavailable` | Redis returns no window, for 10 minutes |
| `HighErrorRate` | Over 5% of requests are 5xx, for 10 minutes |
| `HighLatencyP99` | `/predict` p99 over 200 ms (the SLO), for 10 minutes |
| `ShadowTestErrors` | The candidate failed to score in the last hour |
| `ShadowTestStalled` | The shadow test hasn't recorded an hour in 3 hours |
| `ModelBelowBaseline` | The model's 7-day macro-F1 is below persistence's, with at least 72 resolved hours, for 24 hours |
| `AccuracyJobStale` | The delayed-accuracy job hasn't run in 3 hours |
| `PredictionLogStalled` | No production prediction has resolved in 12 hours |
| `OpsMemoryLow`, `OpsDiskLow` | The ops instance has under 10% memory or 15% disk free, for 10 minutes |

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

    Until production logs predictions, the log line shows `"logged": 0` and the file has no `crypto_watch_macro_f1` yet.

11. **Reload Prometheus** for the new scrape job and rules (on the ops instance):

    ```bash
    promtool check config /opt/crypto-watch/monitoring/prometheus/prometheus.yml
    sudo systemctl reload crypto-watch-prometheus
    ```

    Step 5's target check now lists `ops up` too.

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
