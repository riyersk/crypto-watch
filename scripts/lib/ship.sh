# Shared by scripts/ship.sh and scripts/release.sh (sourced, not run).
#
# Each run reads a hand-off file in .git/ship/ (never committed), logs
# everything to .git/ship/logs/<time>-<script>.log and keeps a one-line
# summary in .git/ship/last.json: the step it reached, the result, and URLs.
# Written for macOS's bash 3.2 as well as newer ones.

SHIP_DIR="$(cd "$(git rev-parse --git-dir)" && pwd)/ship"
SHIP_SCRIPT=${SHIP_SCRIPT:-ship}
STEP=start
SHIP_URL=""

ship_init() {
  mkdir -p "$SHIP_DIR/logs" "$SHIP_DIR/done"
  SHIP_LOG="$SHIP_DIR/logs/$(date -u +%Y%m%dT%H%M%SZ)-$SHIP_SCRIPT.log"
  exec > >(tee -a "$SHIP_LOG") 2>&1
  trap 'ship_failed "line $LINENO: exit $?"' ERR
  echo "== $SHIP_SCRIPT $(date -u +%Y-%m-%dT%H:%M:%SZ) (log: $SHIP_LOG)"
  ship_status running "started"
}

json_escape() {
  printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' | tr '\n\t' '  '
}

# ship_status <running|failed|done> <message>
ship_status() {
  {
    printf '{"script": "%s", "step": "%s", "result": "%s", ' \
      "$SHIP_SCRIPT" "$STEP" "$1"
    printf '"message": "%s", "url": "%s", "log": "%s", "time": "%s"}\n' \
      "$(json_escape "$2")" "$(json_escape "$SHIP_URL")" "$(json_escape "$SHIP_LOG")" \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  } > "$SHIP_DIR/last.json"
}

step() {
  STEP=$1
  echo
  echo "== $STEP: $2"
  ship_status running "$2"
}

ship_failed() {
  trap - ERR
  echo
  echo "!! FAILED at $STEP: $1"
  ship_status failed "$1"
  exit 1
}

die() { ship_failed "$1"; }

ship_done() {
  echo
  echo "== done: $1"
  STEP=done
  ship_status done "$1"
}

require_tools() {
  local tool
  for tool in "$@"; do
    command -v "$tool" >/dev/null 2>&1 || die "$tool isn't installed"
  done
  gh auth status >/dev/null 2>&1 || die "gh isn't logged in (gh auth login)"
}

# fm_get <file> <key>: a value from the front matter between the first two "---" lines.
fm_get() {
  awk -v key="$2" '
    NR == 1 { if ($0 != "---") exit; inside = 1; next }
    inside && $0 == "---" { exit }
    inside {
      i = index($0, ":")
      if (i && substr($0, 1, i - 1) == key) {
        value = substr($0, i + 1)
        sub(/^[ \t]+/, "", value); sub(/[ \t]+$/, "", value)
        print value; exit
      }
    }' "$1"
}

# fm_body <file>: everything after the front matter.
fm_body() {
  awk 'NR == 1 && $0 == "---" { fm = 1; next } fm == 1 && $0 == "---" { fm = 2; next } fm != 1' "$1"
}

require_clean_tree() {
  [ -z "$(git status --porcelain)" ] || die "uncommitted changes:
$(git status --short)"
}

# require_head <expected short or full sha>: HEAD must be that commit.
require_head() {
  case "$(git rev-parse HEAD)" in
    "$1"*) ;;
    *) die "HEAD is $(git rev-parse --short HEAD), the hand-off expects $1 (stale hand-off?)" ;;
  esac
}

# A dropped connection makes gh's --watch commands exit non-zero just as a
# failure does. So when one exits non-zero, ask GitHub for the actual result,
# and keep watching while the run or checks are still going. Give up only after
# WATCH_RETRIES failed attempts in a row (default 20, about 10 minutes offline).
WATCH_RETRIES=${WATCH_RETRIES:-20}

# watch_run <run id>: follow a workflow run to the end; succeeds if it did.
watch_run() {
  local run=$1 lost=0 state
  while :; do
    gh run watch "$run" --exit-status --interval 30 && return 0
    state=$(gh run view "$run" --json status,conclusion -q '"\(.status) \(.conclusion)"' 2>/dev/null || true)
    state=${state% }  # no conclusion yet while the run is going
    case "$state" in
      "completed success") return 0 ;;
      completed*) echo "run $run finished: ${state#completed }"; return 1 ;;
    esac
    lost=$((lost + 1))
    [ "$lost" -le "$WATCH_RETRIES" ] || { echo "lost track of run $run $WATCH_RETRIES times"; return 1; }
    echo "lost track of run $run (${state:-GitHub unreachable}); watching again in 30 s ($lost/$WATCH_RETRIES)"
    sleep 30
  done
}

# checks_result <pr number>: pass, fail, pending or unknown, from each check's
# bucket. gh exits non-zero while checks are pending, so its output decides.
checks_result() {
  local buckets
  buckets=$(gh pr checks "$1" --json bucket -q '.[].bucket' 2>/dev/null || true)
  case "$buckets" in
    "") echo unknown ;;
    *fail* | *cancel*) echo fail ;;
    *pending*) echo pending ;;
    *) echo pass ;;
  esac
}

# watch_checks <pr number>: wait for a PR's checks; succeeds if they all passed.
watch_checks() {
  local number=$1 lost=0 result
  while :; do
    gh pr checks "$number" --watch --fail-fast --interval 20 && return 0
    result=$(checks_result "$number")
    case "$result" in
      pass) return 0 ;;
      fail) return 1 ;;
    esac
    lost=$((lost + 1))
    [ "$lost" -le "$WATCH_RETRIES" ] || { echo "lost track of the checks $WATCH_RETRIES times"; return 1; }
    echo "lost track of the checks on #$number ($result); watching again in 30 s ($lost/$WATCH_RETRIES)"
    sleep 30
  done
}

# archive_handoff <file>: move it to .git/ship/done/ so it can't run twice.
archive_handoff() {
  mv "$1" "$SHIP_DIR/done/$(date -u +%Y%m%dT%H%M%SZ)-$(basename "$1")"
}
