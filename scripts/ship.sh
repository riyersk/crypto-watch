#!/usr/bin/env bash
# Ship a feature branch: tests, push, PR, merge once CI passes, back to develop.
#
#   scripts/ship.sh
#
# Reads .git/ship/pr.md (written for each change; never committed):
#
#   ---
#   title: feat: what the PR does
#   branch: feature/123-something
#   head: 1a2b3c4            the commit to ship (short or full sha)
#   base: develop            optional, default develop
#   tests: all               or test files/names for pytest, space-separated
#   ---
#   The PR body (Markdown).
#
# Refuses unless you're on that branch, at that commit, with a clean tree.
# Then: tests, push (never forced), open or update the PR, wait for the
# required checks, merge (merge commit) and delete the branch, pull the base,
# and archive the hand-off. Stops at the first failure and leaves everything
# as it is. Log: .git/ship/logs/; summary: .git/ship/last.json.
set -Eeuo pipefail
SHIP_SCRIPT=ship
# shellcheck source=scripts/lib/ship.sh
. "$(dirname "$0")/lib/ship.sh"
ship_init

HANDOFF="$SHIP_DIR/pr.md"
BODY="$SHIP_DIR/.pr-body.md"
CHECKS_APPEAR_SECONDS=300

step preflight "checking tools and the hand-off"
require_tools git gh uv
[ -f "$HANDOFF" ] || die "no hand-off at $HANDOFF"
title=$(fm_get "$HANDOFF" title)
branch=$(fm_get "$HANDOFF" branch)
head=$(fm_get "$HANDOFF" head)
base=$(fm_get "$HANDOFF" base); base=${base:-develop}
tests=$(fm_get "$HANDOFF" tests); tests=${tests:-all}
[ -n "$title" ] || die "the hand-off has no title"
[ -n "$branch" ] || die "the hand-off has no branch"
[ -n "$head" ] || die "the hand-off has no head"
fm_body "$HANDOFF" > "$BODY"
[ -s "$BODY" ] || die "the hand-off has no PR body"
echo "title:  $title"
echo "branch: $branch -> $base, at $head; tests: $tests"

case "$branch" in
  develop | main | release/* | back-merge/* | hotfix/*)
    die "$branch isn't a feature branch; releases go through scripts/release.sh" ;;
esac
[ "$(git branch --show-current)" = "$branch" ] || die "you're on $(git branch --show-current), not $branch"
require_head "$head"
require_clean_tree

step tests "uv run pytest ($tests)"
if [ "$tests" = all ]; then
  uv run pytest -q || die "tests failed; nothing was pushed"
else
  # shellcheck disable=SC2086  # one argument per test path
  uv run pytest -q $tests || die "tests failed; nothing was pushed"
fi

step push "git push origin $branch"
git push -u origin "$branch" || die "push failed"

step pr "opening the pull request"
existing=$(gh pr list --head "$branch" --state open --json url -q '.[0].url' 2>/dev/null || true)
if [ -n "$existing" ]; then
  gh pr edit "$branch" --title "$title" --body-file "$BODY" >/dev/null
  SHIP_URL=$existing
  echo "updated $SHIP_URL"
else
  SHIP_URL=$(gh pr create --base "$base" --head "$branch" --title "$title" --body-file "$BODY")
  echo "opened $SHIP_URL"
fi
number=$(gh pr view "$SHIP_URL" --json number -q .number)

step checks "waiting for the required checks on #$number"
# gh exits non-zero both while checks are pending and before any exist, so
# read its output rather than its exit status (pipefail would hide a grep).
checks_started() {
  case "$(gh pr checks "$number" 2>&1 || true)" in
    *"no checks reported"*) return 1 ;;
  esac
}
waited=0
until checks_started; do
  [ "$waited" -lt "$CHECKS_APPEAR_SECONDS" ] || die "no checks started on #$number within ${CHECKS_APPEAR_SECONDS}s"
  sleep 10
  waited=$((waited + 10))
done
gh pr checks "$number" --watch --fail-fast --interval 20 || die "checks failed on #$number: $SHIP_URL"

step merge "merging #$number (merge commit) and deleting $branch"
gh pr merge "$number" --merge --delete-branch
state=$(gh pr view "$number" --json state -q .state)
[ "$state" = MERGED ] || die "#$number is $state, not merged"

step sync "back to $base"
[ "$(git branch --show-current)" = "$base" ] || git checkout "$base"
git pull --ff-only
if git show-ref --verify --quiet "refs/heads/$branch"; then
  git branch -d "$branch"
fi

archive_handoff "$HANDOFF"
rm -f "$BODY"
ship_done "#$number merged into $base: $SHIP_URL"
