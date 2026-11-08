#!/usr/bin/env bash
# Set up a fresh Ubuntu 24.04 instance as the crypto-watch CI runner.
# Run on the instance as the default user (ubuntu):
#   RUNNER_TOKEN=<registration token> bash setup.sh
# See docs/ops/ci-runner.md for creating the instance and getting the token.
set -euo pipefail

: "${RUNNER_TOKEN:?set RUNNER_TOKEN to a registration token}"
REPO_URL=${REPO_URL:-https://github.com/siyer5_ncstate/crypto-watch}
RUNNER_VERSION=${RUNNER_VERSION:-2.338.2}
RUNNER_NAME=${RUNNER_NAME:-crypto-watch-ci}
RUNNER_LABELS=${RUNNER_LABELS:-ci}

# Docker for the image build and smoke test, the AWS CLI for S3 and EC2,
# python3 for the workflow helper scripts, gh for the release bot's PRs.
sudo apt-get update
sudo apt-get install -y docker.io docker-buildx git curl python3 gh
sudo snap install aws-cli --classic
sudo usermod -aG docker "$USER"

# Swap absorbs memory peaks from tests and image builds.
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 4G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

mkdir -p ~/actions-runner
cd ~/actions-runner
curl -fsSL -o runner.tar.gz \
  "https://github.com/actions/runner/releases/download/v$RUNNER_VERSION/actions-runner-linux-x64-$RUNNER_VERSION.tar.gz"
tar xzf runner.tar.gz
rm runner.tar.gz
./config.sh --unattended --replace --url "$REPO_URL" --token "$RUNNER_TOKEN" \
  --name "$RUNNER_NAME" --labels "$RUNNER_LABELS"

sudo ./svc.sh install "$USER"
# By default, systemd stops the whole runner service when a job's process is
# OOM-killed, and svc.sh's unit doesn't restart it. Keep the runner alive
# instead, and restart it if it dies (see docs/ops/ci-runner.md).
unit=$(cat .service)
sudo mkdir -p "/etc/systemd/system/$unit.d"
printf '[Service]\nOOMPolicy=continue\nRestart=always\nRestartSec=10\n' |
  sudo tee "/etc/systemd/system/$unit.d/override.conf" >/dev/null
sudo systemctl daemon-reload
sudo ./svc.sh start

echo "Runner $RUNNER_NAME ($RUNNER_LABELS) installed as $unit"
systemctl show "$unit" -p ActiveState -p OOMPolicy -p Restart
