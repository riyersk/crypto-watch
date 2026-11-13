# Contributing

This project follows **Gitflow**. All work is tracked in GitHub Issues and merged through pull requests, even though the project has a single developer.

## Branches

| Branch | Purpose | Created from | Merges into |
|---|---|---|---|
| `main` | Production. Every commit is a released, tagged version. | — | — |
| `develop` | Integration branch for the next release. Default branch. | `main` | — |
| `feature/<issue#>-<short-name>` | One feature or task | `develop` | `develop` |
| `release/v<major>.<minor>.<patch>` | Release candidate; deployed to staging | `develop` | `main` and `develop` |
| `hotfix/v<major>.<minor>.<patch>` | Urgent production fix | `main` | `main` and `develop` |

Examples: `feature/12-health-endpoint`, `release/v1.0.0`, `hotfix/v1.0.1`.

## Workflow

1. **Open an issue** for every feature or fix, and assign it to yourself.
2. **Branch from `develop`:** `git switch develop && git pull && git switch -c feature/<issue#>-<short-name>`
3. **Commit small and often.** Each commit is one logical step that builds and passes tests on its own.
4. **Open a PR into `develop`.** Fill in the template and include `Closes #<issue#>`. CI (lint + test) must pass before merging.
5. **Merge with a merge commit.** Squash merging is disabled so the incremental history is kept.
6. **Delete the feature branch** after merging.

## Releases

Details, setup and troubleshooting: [docs/ops/releases.md](docs/ops/releases.md).

1. Create `release/vX.Y.Z` from `develop` and push it.
2. Every push to a release branch reruns lint and tests, rebuilds the image, deploys to staging, and runs the health check and chaos suite.
3. If staging fails, commit the fix directly to the release branch and push again. Don't pull in new work from `develop`.
4. When the gates pass, the pipeline opens a PR into `main` and merges it; `main` only accepts PRs whose last commit passed the staging checks. The merge deploys the same image to production and tags `vX.Y.Z`.
5. The pipeline then opens a back-merge PR into `develop` (from `back-merge/vX.Y.Z`, a branch at the merge commit on `main`), so staging fixes reach the next release. It merges itself once CI passes; if it has conflicts, resolve them like any PR.
6. GitHub deletes the release branch when its PR merges; nothing to clean up.

## Shipping with the scripts

The steps above are scripted, for a workflow where the changes are prepared (code, commits and the PR text) and a person runs one command per step. Each script reads a hand-off file in `.git/ship/`, which is never committed and is written for each change.

| Command | Hand-off | Does |
|---|---|---|
| `scripts/ship.sh` | `.git/ship/pr.md` | Tests, push, open or update the PR, wait for the required checks, merge (merge commit) and delete the branch, pull `develop` |
| `scripts/release.sh` | `.git/ship/release.md` | Cut and push `release/vX.Y.Z`, follow `cd-code.yml` through the chaos gate, the merge to `main`, the tag and the back-merge, confirm production's `/health` reports the version, delete the local release branch |
| `scripts/release.sh --resume` | the same | Pick a release up again on its branch, at the pipeline: after a fix was pushed to `release/vX.Y.Z` (it follows that commit's run), or after the script lost track of the run |

A hand-off is front matter plus text:

```markdown
---
title: feat: what the PR does        (release.md: version, reason)
branch: feature/123-something
head: 1a2b3c4                        the commit to ship or release
base: develop                        optional
tests: all                           or test files for pytest, space-separated
---
The PR body (release.md: optional notes).
```

Both refuse to start unless the working copy is exactly what the hand-off describes: the branch (`develop` for a release), the `head` commit and a clean tree. A release also needs `develop` to match `origin` and the branch and tag not to exist yet. So a stale hand-off can't ship something else. They never force-push or bypass branch protection: the PR merges only once the required checks pass. They stop at the first failure and leave everything as it is. A failed release keeps its branch, because fixes go there; commit the fix on it, push, and run `scripts/release.sh --resume`.

A dropped connection doesn't count as a failure. `gh`'s `--watch` exits non-zero both when a run fails and when it loses the connection, so when it does, the scripts ask GitHub for the actual result and keep watching while the run or checks are still going (up to `WATCH_RETRIES` lost connections in a row, default 20, about 10 minutes offline). On success, the hand-off moves to `.git/ship/done/` so it can't run twice.

Every run writes a full log to `.git/ship/logs/<time>-<script>.log` and a one-line summary to `.git/ship/last.json`, with the step it reached, the result and the URLs, so whoever prepared the change can read the outcome. The scripts need `git`, `gh` (logged in) and `uv`; `release.sh` also needs the `crypto-prod` SSH alias. They run with macOS's bash 3.2.

## Hotfixes

1. If production breaks, first roll back to the previous blue/green slot: `gh workflow run deploy.yml --field environment=production --field rollback=true`.
2. Create `hotfix/vX.Y.Z` from `main` (increment the patch version) and commit the fix.
3. The hotfix goes through the same pipeline as a release (CI, staging, chaos suite, PR into `main`, tag, back-merge into `develop`). Hotfixes never skip staging.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>: <short summary in imperative mood>
```

Types: `feat`, `fix`, `test`, `docs`, `ci`, `build`, `refactor`, `chore`.

Examples:

```
feat: add /health endpoint
test: cover /predict input validation
ci: run ruff and pytest on pull requests
```

## Versioning

[Semantic Versioning](https://semver.org/): `MAJOR.MINOR.PATCH`. Model versions are tracked separately in the MLflow Registry and are not part of the code version.
