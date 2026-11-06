# CI runner on the ops instance

GitHub-hosted runners are disabled for the organization, so CI runs on a self-hosted runner installed on the ops instance (`~/actions-runner`, version 2.338.2, as a systemd service via `svc.sh`). It shares the machine with the streamer, Redis and MLflow; #53 moves it to its own instance.

Every CI job runs as `ubuntu` on this machine. See #53 for what that exposes and the plan to isolate it.

## Keep the service running after a job is killed

By default, when the kernel's out-of-memory killer kills any process in the runner's service (for example a test run), systemd stops the **whole service**, and `svc.sh`'s unit doesn't restart it. The runner then stays offline and every job queues until someone restarts it. That happened on 2026-11-06: a test job was killed at 16:14 UTC and the runner was down for 21 minutes.

This override keeps the runner alive when a job's process is killed, and restarts it if the runner itself dies:

```bash
unit=$(systemctl list-units --type=service --no-legend 'actions.runner.*' | awk '{print $1}')
sudo mkdir -p "/etc/systemd/system/$unit.d"
printf '[Service]\nOOMPolicy=continue\nRestart=always\nRestartSec=10\n' |
  sudo tee "/etc/systemd/system/$unit.d/override.conf"
sudo systemctl daemon-reload && sudo systemctl restart "$unit"
systemctl show "$unit" -p OOMPolicy -p Restart     # OOMPolicy=continue, Restart=always
```

The killed job still fails (and shows in its log), but the next job runs.

## Memory

The instance is a t3.medium (4 GB). To keep CI jobs from being killed:

- MLflow runs with one worker and without its periodic task runner (see `ops/systemd/crypto-watch-mlflow.service`).
- A 4 GB swap file (`/swapfile`, in `/etc/fstab`) absorbs peaks:

  ```bash
  sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile
  sudo mkswap /swapfile && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
  ```

## Troubleshooting

- **Jobs queued, nothing running:** `gh api repos/siyer5_ncstate/crypto-watch/actions/runners --jq '.runners[] | {name, status, busy}'`. If it's offline, check `journalctl -u "actions.runner.*" -n 40 --no-pager` and restart with `cd ~/actions-runner && sudo ./svc.sh stop; sudo ./svc.sh start`.
- **A job ended with exit code 137:** it was killed, almost always for memory. `journalctl -k | grep -i "killed process"` shows what was killed.
