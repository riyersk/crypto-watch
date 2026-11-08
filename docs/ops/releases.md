# Releases: from a release branch to production

`.github/workflows/cd-code.yml` takes code from a `release/vX.Y.Z` or `hotfix/vX.Y.Z` branch to production, following Gitflow ([CONTRIBUTING.md](../../CONTRIBUTING.md)). The image is built once; production runs the exact digest that passed staging.

```
push to release/vX.Y.Z                         push to main (the release merge)
──────────────────────                         ──────────────────────────────
checks       ci-code: lint, tests, regression  production-image  image built for the
build        image → GHCR, by digest                             merged commit (by digest)
staging      deploy.yml (blue/green)           production        deploy.yml (blue/green)
chaos-suite  Week 4 (placeholder now)          release           tag vX.Y.Z + GitHub release,
staging-deploy  gate                                             back-merge PR → develop
pr-to-main   opens the PR into main and merges it
```

Any failure stops the run, and nothing after it happens: a failed staging deploy leaves staging on its previous slot, and nothing reaches `main`. Fix it on the release branch and push again; the whole run repeats on the new commit.

## Rules

| Branch | Rule |
|---|---|
| `main` | Changes only through a PR, merge commits only, and only when the PR's last commit passed **`staging-deploy`** and **`chaos-suite`**. No force pushes or deletion. No one bypasses these, the pipeline included. |
| `release/**`, `hotfix/**` | No force pushes; deletion only by repository admins (after the back-merge) |
| `develop` | PR with the CI checks, as before; the back-merge PR goes through it too |

Because `staging-deploy` and `chaos-suite` only run on release and hotfix branches, a PR from anywhere else can never satisfy them: in practice only a release or hotfix that passed staging can reach `main`, and GitHub, not the workflow, enforces it.

**Why a token rather than a bot app.** The plan was a GitHub App as a release bot, so that only the bot could merge into `main`. On an Enterprise Managed User account, an app can only be installed on organizations in the enterprise, not on a personal repository like this one. So the pipeline uses a fine-grained token you own (`RELEASE_BOT_TOKEN`), and merges and releases show as yours. The trade: GitHub can't restrict merging to one token, so "only the bot merges" becomes "nobody merges without the staging checks", which GitHub enforces for everyone.

## Setup

1. **Create the release token:** GitHub → your profile → Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token.
   - Name: `crypto-watch-release`; expiration: up to a year (put a reminder in your calendar)
   - Repository access: **Only select repositories** → `crypto-watch`
   - Permissions: **Contents: Read and write**, **Pull requests: Read and write**, **Workflows: Read and write** (to merge PRs that change workflows); nothing else

   Then store it; `gh` waits for you to paste it and press Enter:

   ```bash
   gh secret set RELEASE_BOT_TOKEN
   ```

   When it expires, generate a new one the same way and set the secret again.

2. **Allow auto-merge** (the back-merge PR waits for CI):

   ```bash
   gh api -X PATCH repos/siyer5_ncstate/crypto-watch -F allow_auto_merge=true >/dev/null
   ```

3. **Rulesets** for `main` and for release/hotfix branches:

   ```bash
   gh api -X POST repos/siyer5_ncstate/crypto-watch/rulesets --input ops/github/ruleset-main.json
   gh api -X POST repos/siyer5_ncstate/crypto-watch/rulesets --input ops/github/ruleset-release.json
   gh api repos/siyer5_ncstate/crypto-watch/rulesets --jq '.[] | "\(.id)  \(.name)  \(.enforcement)"'
   ```

   Take screenshots of both rulesets (repo → Settings → Rules → Rulesets) for the report.

4. **`gh` on the CI runner** (new runners get it from `setup.sh`):

   ```bash
   ssh crypto-ci 'sudo apt-get install -y gh && gh --version | head -1'
   ```

## Cutting a release

```bash
git switch develop && git pull
git switch -c release/v1.0.0
git push -u origin release/v1.0.0
gh run watch
```

Watch the `cd-code` run on the release branch; when it merges into `main`, a second `cd-code` run deploys production, tags `v1.0.0` and opens the back-merge PR from `back-merge/v1.0.0` (a branch at the merge commit on `main`), which merges itself once CI passes. GitHub deletes the release branch when its PR merges (the repository's "automatically delete head branches" setting), and the back-merge branch the same way; nothing needs either afterwards.

**Fixes during staging:** commit to the release branch and push. Never merge new work from `develop` into a release branch.

## Hotfixes

1. Roll production back first if the bug is live: `gh workflow run deploy.yml --field environment=production --field rollback=true`.
2. `git switch main && git pull && git switch -c hotfix/v1.0.1`, commit the fix, push. The same pipeline runs, through staging.

## Troubleshooting

- **"Branch must be release/vX.Y.Z":** the branch name decides the version; rename the branch.
- **`production-image` can't find the image:** `main`'s newest commit must be the merge commit of a release or hotfix branch; the image tagged `sha-<that branch's last commit>` must exist in GHCR.
- **Opening or merging the PR fails with 403 or "Bad credentials":** `RELEASE_BOT_TOKEN` has expired or lacks a permission above; generate a new one and set the secret again.
- **The merge into `main` is refused:** the PR's last commit must have passed `staging-deploy` and `chaos-suite`; a push to the release branch after those checks starts a new run, and the merge waits for it.
- **The back-merge PR has conflicts:** resolve them on a branch from the release branch, like any PR into `develop`.
