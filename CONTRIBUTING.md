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
