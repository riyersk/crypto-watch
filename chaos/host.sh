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
#   boot-id              this boot's ID (changes with every boot)
#   restart-live         restart the live container (docker restart)
#   reload               POST /reload on the live slot; JSON body, then the HTTP status on the last line
#   live-health          GET /health from the live slot
#   live-image           the image the live slot runs
#   corrupt-cache        overwrite the live model's cached copy with garbage
#   drop-cache           delete the live model's cached copy (it must be downloaded again)
#   block <port>         drop staging's traffic to the ops instance on <port> (5000 MLflow, 6379 Redis)
#   netem delay <ms> | netem loss <percent>
#                        degrade staging's traffic to the ops instance (tc netem)
#   fill-disk            fill the root file system for everyone but root (who keeps
#                        ext4's reserved 5%, so the system itself keeps running)
#   restore              undo everything: stress, firewall rules, netem, the fill file,
#                        and start any stopped slot container
set -euo pipefail

ENV_FILE=/etc/crypto-watch/app.env
SLOT_FILE=/etc/crypto-watch/active-slot
declare -A PORTS=([blue]=8001 [green]=8002)

# Staging serves the @staging alias; production never does.
if ! sudo grep -q '^MODEL_URI=.*@staging$' "$ENV_FILE"; then
  echo "Refusing: this host isn't staging ($ENV_FILE doesn't serve @staging)" >&2
  exit 3
fi

command=${1:?usage: host.sh <command> [args] (see the top of this file)}
shift

CHAOS_TAG=crypto-watch-chaos
FILL_FILE=/var/tmp/crypto-watch-chaos-fill
CACHE_DIR=/var/lib/crypto-watch/models

live_slot() { sudo cat "$SLOT_FILE"; }
live_port() { echo "${PORTS[$(live_slot)]}"; }
# The ops instance's private IP, from the MLflow address in the app's settings.
ops_ip() { sudo sed -n 's#^MLFLOW_TRACKING_URI=http://\([0-9.]*\):.*#\1#p' "$ENV_FILE"; }
egress_if() { ip route get "$(ops_ip)" | sed -n 's/.* dev \([^ ]*\).*/\1/p'; }
live_model_file() {
  # The cached model.pt of the version the live slot serves (name/version from /health).
  local version
  version=$(curl -s --max-time 5 "http://127.0.0.1:$(live_port)/health" |
    python3 -c 'import json, sys; print(json.load(sys.stdin)["model_registry_version"] or "")')
  [ -n "$version" ] || { echo "The live slot reports no registry version" >&2; exit 4; }
  echo "$CACHE_DIR/$version/model.pt"
}
unblock_all() {
  # `|| true` after grep: finding no chaos rules (the usual case) isn't an error.
  local chain rule
  for chain in DOCKER-USER OUTPUT; do
    { sudo iptables -S "$chain" 2>/dev/null | grep -- "$CHAOS_TAG" || true; } |
      sed 's/^-A/-D/' | while read -r rule; do eval "sudo iptables $rule"; done
  done
}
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
    code=$(( 10#${code:-0} ))  # a timeout gives "000", which isn't a JSON number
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
  boot-id)
    cat /proc/sys/kernel/random/boot_id
    ;;
  reboot)
    echo "Rebooting $(hostname)" >&2
    sudo systemd-run --on-active=2 --quiet systemctl reboot
    ;;
  restart-live)
    echo "Restarting $(container "$(live_slot)")" >&2
    sudo docker restart "$(container "$(live_slot)")" >/dev/null
    ;;
  reload)
    token=$(sudo sed -n 's/^RELOAD_TOKEN=//p' "$ENV_FILE")
    curl -s --max-time 120 -w '\n%{http_code}\n' -X POST -H "Authorization: Bearer $token" \
      "http://127.0.0.1:$(live_port)/reload"
    ;;
  live-health)
    curl -s --max-time 10 "http://127.0.0.1:$(live_port)/health"
    ;;
  live-image)
    sudo docker inspect --format '{{.Config.Image}}' "$(container "$(live_slot)")"
    ;;
  corrupt-cache)
    file=$(live_model_file)
    echo "Corrupting $file" >&2
    head -c 4096 /dev/urandom | sudo tee "$file" >/dev/null
    ;;
  drop-cache)
    file=$(live_model_file)
    echo "Deleting $file" >&2
    sudo rm -f "$file"
    ;;
  block)
    port=${1:?block <port>}
    ip=$(ops_ip)
    echo "Dropping traffic to $ip:$port" >&2
    # Containers' traffic is forwarded (DOCKER-USER); the host's own goes through OUTPUT.
    for chain in DOCKER-USER OUTPUT; do
      sudo iptables -I "$chain" -p tcp -d "$ip" --dport "$port" -j DROP \
        -m comment --comment "$CHAOS_TAG"
    done
    ;;
  netem)
    kind=${1:?netem delay <ms> | netem loss <percent>}
    value=${2:?netem delay <ms> | netem loss <percent>}
    dev=$(egress_if)
    case "$kind" in
      delay) impairment="delay ${value}ms" ;;
      loss) impairment="loss ${value}%" ;;
      *) echo "netem delay|loss" >&2; exit 2 ;;
    esac
    sudo tc qdisc del dev "$dev" root 2>/dev/null || true
    # Only traffic to the ops instance is impaired: SSH from the CI runner and
    # the load itself are untouched.
    sudo tc qdisc add dev "$dev" root handle 1: prio
    sudo tc qdisc add dev "$dev" parent 1:3 handle 30: netem $impairment
    sudo tc filter add dev "$dev" protocol ip parent 1:0 prio 3 u32 \
      match ip dst "$(ops_ip)/32" flowid 1:3
    echo "netem $impairment on $dev to $(ops_ip)" >&2
    ;;
  fill-disk)
    # Fill what non-root users (the app runs as uid 10001) may still write.
    # Most of it at once with fallocate, leaving 256 MB: asking for exactly
    # what df reported fails, since something always writes in between and
    # the file needs a few blocks of its own. Then the rest as an ordinary
    # user until the disk says full, which is exactly where the app would
    # hit it (root keeps ext4's reserve, so the system itself keeps running).
    free_kb=$(df --output=avail / | tail -1)
    bulk_kb=$(( free_kb - 256 * 1024 ))
    if [ "$bulk_kb" -gt 0 ]; then
      echo "Filling / with $(( bulk_kb / 1024 )) MB, then the rest" >&2
      sudo fallocate -l "${bulk_kb}K" "$FILL_FILE"
    fi
    # 1 MB blocks stop with up to 1 MB still free, which a model file fits in;
    # then 4 KB blocks, appended, until the disk is full.
    sudo -u nobody dd if=/dev/zero of="$FILL_FILE.rest" bs=1M status=none 2>/dev/null || true
    sudo -u nobody dd if=/dev/zero of="$FILL_FILE.rest" bs=4K oflag=append conv=notrunc \
      status=none 2>/dev/null || true
    # Keep it full until restore: anything that frees space meanwhile (Docker
    # removing a container's layers, a log being deleted) would otherwise
    # let the model download succeed. Same 4 KB appends, every 100 ms.
    sudo systemctl stop chaos-fill.service 2>/dev/null || true
    sudo systemd-run --unit chaos-fill --collect --quiet -p User=nobody \
      sh -c "while :; do dd if=/dev/zero of='$FILL_FILE.rest' bs=4K oflag=append conv=notrunc status=none 2>/dev/null; sleep 0.1; done"
    left_kb=$(sudo -u nobody df --output=avail / | tail -1)
    df -h / >&2
    [ "$left_kb" -lt 64 ] || { echo "Still ${left_kb} KB free after filling" >&2; exit 4; }
    ;;
  free-kb)
    # What non-root users can still write on /, in KB.
    sudo -u nobody df --output=avail / | tail -1 | tr -d ' '
    ;;
  restore)
    # Every step is attempted whatever happened before it; restore fails only
    # if something it attempted is still in place afterwards.
    set +e
    sudo systemctl stop chaos-stress.service 2>/dev/null
    sudo systemctl stop chaos-fill.service 2>/dev/null
    unblock_all
    dev=$(egress_if)
    sudo tc qdisc del dev "$dev" root 2>/dev/null
    sudo rm -f "$FILL_FILE" "$FILL_FILE.rest"
    for slot in blue green; do
      name=$(container "$slot")
      if [ "$(sudo docker inspect --format '{{.State.Status}}' "$name" 2>/dev/null)" = exited ]; then
        echo "Starting $name" >&2
        sudo docker start "$name" >/dev/null
      fi
    done
    left=""
    systemctl is-active --quiet chaos-stress.service && left+=" stress-ng"
    systemctl is-active --quiet chaos-fill.service && left+=" disk-filler"
    sudo iptables -S DOCKER-USER 2>/dev/null | grep -q -- "$CHAOS_TAG" && left+=" iptables"
    sudo iptables -S OUTPUT 2>/dev/null | grep -q -- "$CHAOS_TAG" && left+=" iptables(OUTPUT)"
    sudo tc qdisc show dev "$dev" | grep -q netem && left+=" netem"
    { [ -e "$FILL_FILE" ] || [ -e "$FILL_FILE.rest" ]; } && left+=" fill-file"
    set -e
    if [ -n "$left" ]; then
      echo "Still in place after restore:$left" >&2
      exit 5
    fi
    status
    ;;
  *)
    echo "Unknown command: $command" >&2
    exit 2
    ;;
esac
