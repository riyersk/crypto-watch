#!/usr/bin/env bash
# Run host.sh on a host from the CI runner, with the deploy key in $DEPLOY_KEY:
#
#   ops/cd-model/on-host.sh <host> <command> [args]
#
# Runs ops/cd-model/host.sh, or the script in $HOST_SCRIPT (chaos/host.sh).
#
# Host keys are handled as Ansible does (ansible/ansible.cfg): accept a new
# host's key, refuse a changed one.
set -euo pipefail
host=${1:?usage: on-host.sh <host> <command> [args]}
shift
exec ssh -i "${DEPLOY_KEY:?set DEPLOY_KEY to the deploy key file}" \
  -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 \
  "ubuntu@$host" bash -s -- "$@" < "${HOST_SCRIPT:-$(dirname "$0")/host.sh}"
