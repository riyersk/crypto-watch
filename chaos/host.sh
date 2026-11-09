#!/usr/bin/env bash
# Fault injection on the STAGING host, piped over SSH by chaos/run.py:
#
#   HOST_SCRIPT=chaos/host.sh ops/cd-model/on-host.sh <staging> <command> [args]
#
# Refuses to run anywhere but staging (checked from the host's own settings).
#
# Commands (JSON on stdout where there's a result; everything else on stderr):
#   status               live slot, and each slot's container state and /health
#   kill-live            SIGKILL the live container's main process (a crash; Docker restarts it)
#   oom-live             make the live container run out of memory (see below)
#   stress <seconds>     saturate every CPU with stress-ng, as a transient unit
#   reboot               reboot the host
#   restore              undo everything: stop stress, start any stopped slot container
set -euo pipefail

ENV_FILE=/etc/crypto-watch/app.env
SLOT_FILE=/etc/crypto-watch/active-slot
declare -A PORTS=([blue]=8001 [green]=8002)

# Staging serves the @staging alias; production never does.
if ! sudo grep -q '^MODEL_URI=.*@staging$' "$ENV_FILE"; then
  echo "Refusing: this host isn't staging ($ENV_FILE doesn't serve @staging)" >&2
  exit 3
fi

command=${1:?usage: host.sh status|kill-live|oom-live|stress <s>|reboot|restore}
shift

live_slot() { sudo cat "$SLOT_FILE"; }
container() { echo "crypto-watch-$1"; }

status() {
  local live slot name state restarts oom code
  live=$(live_slot)
  printf '{"live": "%s", "slots": {' "$live"
  local first=1
  for slot in blue green; do
    name=$(container "$slot")
    if sudo docker inspect "$name" >/dev/null 2>&1; then
      read -r state restarts oom < <(sudo docker inspect \
        --format '{{.State.Status}} {{.RestartCount}} {{.State.OOMKilled}}' "$name")
    else
      state=missing restarts=0 oom=false
    fi
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:${PORTS[$slot]}/health" || true)
    [ $first -eq 1 ] || printf ', '
    first=0
    printf '"%s": {"state": "%s", "restarts": %s, "oom_killed": %s, "health": %s}' \
      "$slot" "$state" "$restarts" "$oom" "${code:-0}"
  done
  printf '}}\n'
}

main_pid() { sudo docker inspect --format '{{.State.Pid}}' "$(container "$(live_slot)")"; }

case "$command" in
  status)
    status
    ;;
  kill-live)
    # SIGKILL from the host, like a crash: `docker kill` would count as a
    # deliberate stop and suppress the restart policy.
    pid=$(main_pid)
    echo "Killing $(container "$(live_slot)") (pid $pid)" >&2
    sudo kill -9 "$pid"
    ;;
  oom-live)
    # Fill the live container's memory limit. Its main process (uvicorn) is
    # made the kernel's first choice to kill, as if the app itself had leaked:
    # otherwise the OOM killer would just kill the allocating helper.
    name=$(container "$(live_slot)")
    pid=$(main_pid)
    echo 1000 | sudo tee "/proc/$pid/oom_score_adj" >/dev/null
    echo "Filling $name's memory (main pid $pid)" >&2
    sudo docker exec "$name" python -c '
import time
hog = []
while True:
    hog.append(bytearray(64 * 1024 * 1024))
    time.sleep(0.05)
' >&2 || true
    ;;
  stress)
    seconds=${1:?stress <seconds>}
    sudo systemctl stop chaos-stress.service 2>/dev/null || true
    sudo systemd-run --unit chaos-stress --collect --quiet \
      stress-ng --cpu 0 --cpu-load 100 --timeout "${seconds}s"
    echo "stress-ng on every CPU for ${seconds}s" >&2
    ;;
  reboot)
    echo "Rebooting $(hostname)" >&2
    sudo systemd-run --on-active=2 --quiet systemctl reboot
    ;;
  restore)
    sudo systemctl stop chaos-stress.service 2>/dev/null || true
    for slot in blue green; do
      name=$(container "$slot")
      if [ "$(sudo docker inspect --format '{{.State.Status}}' "$name" 2>/dev/null)" = exited ]; then
        echo "Starting $name" >&2
        sudo docker start "$name" >/dev/null
      fi
    done
    status
    ;;
  *)
    echo "Unknown command: $command" >&2
    exit 2
    ;;
esac
