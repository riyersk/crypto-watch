#!/usr/bin/env bash
# Reload a host and wait for its /health to report a model version:
#
#   ops/cd-model/wait-for-version.sh <host> <name/version>
#
# Exits 0 once /health reports it within $PROMOTION_TIMEOUT_SECONDS (default 30)
# of the reload request, 1 otherwise. Logs go to stderr.
set -uo pipefail
host=${1:?usage: wait-for-version.sh <host> <name/version>}
expected=${2:?usage: wait-for-version.sh <host> <name/version>}
timeout=${PROMOTION_TIMEOUT_SECONDS:-30}
dir=$(dirname "$0")

SECONDS=0
reload=$("$dir/on-host.sh" "$host" reload) || true
echo "reload: $reload" >&2

while (( SECONDS < timeout )); do
  serving=$("$dir/on-host.sh" "$host" health 2>/dev/null |
    python3 -c 'import json, sys; print(json.load(sys.stdin).get("model_registry_version") or "")' \
    2>/dev/null) || serving=""
  if [[ "$serving" == "$expected" ]]; then
    echo "$host serves $expected after ${SECONDS}s" >&2
    exit 0
  fi
  echo "$host serves ${serving:-nothing yet}; waiting for $expected" >&2
  sleep 3
done
echo "$host didn't report $expected within ${timeout}s" >&2
exit 1
