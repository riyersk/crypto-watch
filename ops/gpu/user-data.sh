#!/bin/bash
# Boot script for the GPU instance (placeholders filled in by launch.sh).
# Installs the GitHub Actions runner, runs exactly one job, then shuts down.
# Shutdown terminates the instance (instance-initiated shutdown behavior).
set -euxo pipefail
trap 'shutdown -h now' ERR

# Hard cap, set first: even if the runner hangs or never gets a job, the
# instance is gone after this many minutes.
shutdown -h +__MAX_MINUTES__

useradd --create-home --shell /bin/bash runner
cd /home/runner
curl -fsSL -o runner.tar.gz \
  "https://github.com/actions/runner/releases/download/v__RUNNER_VERSION__/actions-runner-linux-x64-__RUNNER_VERSION__.tar.gz"
tar xzf runner.tar.gz && rm runner.tar.gz
./bin/installdependencies.sh
chown -R runner:runner /home/runner

# The just-in-time config registers the runner for one job; run.sh exits after it.
sudo -u runner ./run.sh --jitconfig "__JIT_CONFIG__" || true
shutdown -h now
