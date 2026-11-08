#!/usr/bin/env bash
# Runs on a staging or production host for cd-model.yml, piped over SSH:
#
#   ssh ubuntu@<host> bash -s -- <command> [args] < ops/cd-model/host.sh
#
# Commands:
#   reload                 POST /reload on the live slot (token read on the host)
#   health                 GET /health from the live slot
#   check [args]           app.checks health, in a fresh container of the live
#                          slot's image (the code this host serves), not the
#                          serving container
#   evaluate|decide [args] app.checks in the live slot's container
#
# Output is JSON on stdout; everything else goes to stderr.
set -euo pipefail

ENV_FILE=/etc/crypto-watch/app.env
SLOT_FILE=/etc/crypto-watch/active-slot
MEMORY_LIMIT=768m  # same as the serving containers (ansible/playbooks/deploy.yml)

command=${1:?usage: host.sh reload|health|check|evaluate|decide [args]}
shift

live_container() {
  echo "crypto-watch-$(sudo cat "$SLOT_FILE")"
}

case "$command" in
  reload)
    token=$(sudo sed -n 's/^RELOAD_TOKEN=//p' "$ENV_FILE")
    curl -sS --max-time 120 -X POST -H "Authorization: Bearer $token" http://localhost/reload
    ;;
  health)
    curl -sS --max-time 10 http://localhost/health
    ;;
  check)
    image=$(sudo docker inspect --format '{{.Config.Image}}' "$(live_container)")
    echo "Checking with $image" >&2
    sudo docker run --rm --env-file "$ENV_FILE" -e MODEL_CACHE_DIR=/tmp/cw-models \
      --memory "$MEMORY_LIMIT" "$image" python -m app.checks health "$@"
    ;;
  evaluate|decide)
    sudo docker exec "$(live_container)" python -m app.checks "$command" "$@"
    ;;
  *)
    echo "Unknown command: $command" >&2
    exit 2
    ;;
esac
