#!/usr/bin/env bash
# Cut a release from develop and see it through to production, then clean up.
#
#   scripts/release.sh             cut the release from develop
#   scripts/release.sh --resume    pick it up again on release/<version>, after
#                                  pushing a fix there or losing the connection
#
# Reads .git/ship/release.md (written for each release; never committed):
#
#   ---
#   version: v1.8.0
#   reason: minor: the shadow test reports behaviour instead of judging it
#   head: 1a2b3c4            the develop commit to release
#   ---
#   Optional notes (not used by the script).
#
# Refuses unless you're on develop, at that commit, matching origin, with a
# clean tree, and neither the release branch nor the tag exists. Then it cuts
# and pushes release/<version>, which starts cd-code.yml (CI, staging, health
# check, chaos gate, merge to main, production, tag, back-merge), and waits for
# each of those. It confirms production's /health reports the version before
# deleting the local release branch. On any failure it stops and leaves the
# release branch alone: fixes go there (CONTRIBUTING.md). Needs the crypto-prod
# SSH alias. Log: .git/ship/logs/; summary: .git/ship/last.json.
set -Eeuo pipefail
SHIP_SCRIPT=release
# shellcheck source=scripts/lib/ship.sh
. "$(dirname "$0")/lib/ship.sh"
ship_init

HANDOFF="$SHIP_DIR/release.md"
WORKFLOW=cd-code.yml
RUN_APPEARS_SECONDS=300
TAG_SECONDS=1800
BACK_MERGE_SECONDS=3600
PRODUCTION_SECONDS=600

# wait_for <seconds> <what> <command...>: retry the command every 20 s until it succeeds.
wait_for() {
  local limit=$1 what=$2 waited=0
  shift 2
  until "$@"; do
    [ "$waited" -lt "$limit" ] || die "$what didn't happen within $((limit / 60)) minutes"
    sleep 20
    waited=$((waited + 20))
  done
}

resume=false
case "${1:-}" in
  "") ;;
  --resume) resume=true ;;
  *) die "usage: scripts/release.sh [--resume]" ;;
esac

step preflight "checking tools, the hand-off and the branch"
require_tools git gh
[ -f "$HANDOFF" ] || die "no hand-off at $HANDOFF"
version=$(fm_get "$HANDOFF" version)
reason=$(fm_get "$HANDOFF" reason)
head=$(fm_get "$HANDOFF" head)
echo "$version" | grep -Eq '^v[0-9]+\.[0-9]+\.[0-9]+$' || die "version '$version' isn't vX.Y.Z"
[ -n "$reason" ] || die "the hand-off has no reason for the version"
[ -n "$head" ] || die "the hand-off has no head"
branch="release/$version"
echo "version: $version ($reason), from develop at $head"

git fetch --quiet --prune origin
if $resume; then
  # Follow the newest run on the branch: after a fix is pushed there, that's its run.
  [ "$(git branch --show-current)" = "$branch" ] || die "you're on $(git branch --show-current), not $branch"
  require_clean_tree
  [ -n "$(git ls-remote --heads origin "$branch")" ] || die "$branch isn't on GitHub; nothing to resume"
  [ "$(git rev-parse HEAD)" = "$(git rev-parse "origin/$branch")" ] ||
    die "$branch doesn't match origin/$branch (push the fix first)"
  echo "resuming $branch at $(git rev-parse --short HEAD)"
else
  [ "$(git branch --show-current)" = develop ] || die "you're on $(git branch --show-current), not develop"
  require_clean_tree
  [ "$(git rev-parse HEAD)" = "$(git rev-parse origin/develop)" ] ||
    die "develop doesn't match origin/develop (git pull --ff-only first)"
  require_head "$head"
  ! git show-ref --verify --quiet "refs/heads/$branch" || die "$branch already exists locally"
  [ -z "$(git ls-remote --heads origin "$branch")" ] || die "$branch already exists on GitHub"
  [ -z "$(git ls-remote --tags origin "refs/tags/$version")" ] || die "tag $version already exists"

  step cut "creating and pushing $branch"
  git checkout -b "$branch"
  git push -u origin "$branch" || die "push failed"
fi

step pipeline "following $WORKFLOW on $branch"
# The run for this exact commit: after a fix is pushed, an older failed run on
# the branch is still the newest until GitHub starts the new one.
commit=$(git rev-parse HEAD)
run_id() {
  gh run list --workflow "$WORKFLOW" --branch "$branch" --commit "$commit" --limit 1 \
    --json databaseId -q '.[0].databaseId' 2>/dev/null || true
}
has_run() { [ -n "$(run_id)" ]; }
wait_for "$RUN_APPEARS_SECONDS" "a $WORKFLOW run on $branch at ${commit:0:7}" has_run
run=$(run_id)
SHIP_URL=$(gh run view "$run" --json url -q .url 2>/dev/null || echo "run $run")
echo "run: $SHIP_URL"
watch_run "$run" ||
  die "the release pipeline failed: $SHIP_URL ($branch is left for the fix; then scripts/release.sh --resume)"

step tag "waiting for tag $version"
tagged() { [ -n "$(git ls-remote --tags origin "refs/tags/$version")" ]; }
wait_for "$TAG_SECONDS" "the $version tag" tagged

step back-merge "waiting for the back-merge into develop"
back_merge_state() {
  gh pr list --head "back-merge/$version" --state all --limit 1 \
    --json state,mergeable,url -q '.[0] | "\(.state) \(.mergeable) \(.url)"' 2>/dev/null
}
back_merged() {
  local info
  info=$(back_merge_state)
  case "$info" in
    MERGED*) return 0 ;;
    *CONFLICTING*) die "the back-merge has conflicts; resolve them like any PR: ${info##* }" ;;
    CLOSED*) die "the back-merge was closed without merging: ${info##* }" ;;
  esac
  return 1
}
wait_for "$BACK_MERGE_SECONDS" "the back-merge" back_merged
echo "merged: $(back_merge_state | awk '{print $3}')"

step production "confirming production serves $version"
serving() {
  ssh crypto-prod 'curl -s --max-time 5 localhost/health' 2>/dev/null |
    grep -Eq "\"app_version\": *\"$version\""
}
wait_for "$PRODUCTION_SECONDS" "production reporting $version" serving
echo "production /health: app_version $version"

step cleanup "back to develop; deleting the local $branch"
git checkout develop
git pull --ff-only
git fetch --quiet --prune origin
git branch -d "$branch"

archive_handoff "$HANDOFF"
ship_done "$version is in production; $SHIP_URL"
