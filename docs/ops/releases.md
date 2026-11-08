# Releases: from a release branch to production

`.github/workflows/cd-code.yml` takes code from a `release/vX.Y.Z` or `hotfix/vX.Y.Z` branch to production, following Gitflow ([CONTRIBUTING.md](../../CONTRIBUTING.md)). The image is built once; production runs the exact digest that passed staging.

```
push to release/vX.Y.Z                         push to main (the bot's merge)
──────────────────────                         ──────────────────────────────
checks       ci-code: lint, tests, regression  production-image  image built for the
build        image → GHCR, by digest                             merged commit (by digest)
staging      deploy.yml (blue/green)           production        deploy.yml (blue/green)
chaos-suite  Week 4 (placeholder now)          release           tag vX.Y.Z + GitHub release,
staging-deploy  gate                                             back-merge PR → develop
pr-to-main   release bot opens the PR and merges it
```

Any failure stops the run, and nothing after it happens: a failed staging deploy leaves staging on its previous slot, and nothing reaches `main`. Fix it on the release branch and push again; the whole run repeats on the new commit.

## Rules

| Branch | Rule |
|---|---|
| `main` | Only the release bot can change it (the `update` rule, with the bot as the only bypass), only through a PR, merge commits only, no force pushes or deletion. Required checks `staging-deploy` and `chaos-suite`. |
| `release/**`, `hotfix/**` | No force pushes; deletion only by repository admins (after the back-merge) |
| `develop` | PR with the CI checks, as before; the back-merge PR goes through it too |

The bot bypasses `main`'s rules so it can merge, which means GitHub doesn't itself re-check the required checks for the bot. The order of jobs does: the PR is only opened after `staging-deploy` passed in the same run. The rules' real job is that nobody else, including you, can push or merge to `main`.

## Setup

1. **Create the release bot** (a GitHub App): your GitHub profile → Settings → Developer settings → GitHub Apps → New GitHub App.
   - Name: `crypto-watch-release-bot` (must be unique on GitHub; add a suffix if taken); homepage: the repo URL
   - Webhook: **off**
   - Repository permissions: **Contents: Read and write**, **Pull requests: Read and write**, **Workflows: Read and write** (to merge PRs that change workflows); everything else no access
   - Where can it be installed: **Only on this account**

   Create it, note the **App ID**, then **Generate a private key** (downloads a `.pem`). Install it: the app's page → Install App → your account → **Only select repositories** → `crypto-watch`.

2. **Give workflows the bot's identity**, then delete the downloaded key file:

   ```bash
   gh variable set RELEASE_BOT_APP_ID --body <App ID>
   gh secret set RELEASE_BOT_PRIVATE_KEY < ~/Downloads/<app-name>.<date>.private-key.pem
   rm ~/Downloads/<app-name>.*.private-key.pem
   ```

   Workflows exchange it for a token that lasts an hour (`actions/create-github-app-token`).

3. **Allow auto-merge** (the back-merge PR waits for CI):

   ```bash
   gh api -X PATCH repos/siyer5_ncstate/crypto-watch -F allow_auto_merge=true >/dev/null
   ```

4. **Rulesets** for `main` and for release/hotfix branches:

   ```bash
   APP_ID=<App ID>
   sed "s/__APP_ID__/$APP_ID/" ops/github/ruleset-main.json |
     gh api -X POST repos/siyer5_ncstate/crypto-watch/rulesets --input -
   gh api -X POST repos/siyer5_ncstate/crypto-watch/rulesets --input ops/github/ruleset-release.json
   gh api repos/siyer5_ncstate/crypto-watch/rulesets --jq '.[] | "\(.id)  \(.name)  \(.enforcement)"'
   ```

   Take screenshots of both rulesets (repo → Settings → Rules → Rulesets) for the report.

5. **`gh` on the CI runner** (new runners get it from `setup.sh`):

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

Watch the `cd-code` run on the release branch; when the bot merges into `main`, a second `cd-code` run deploys production, tags `v1.0.0` and opens the back-merge PR, which merges itself once CI passes. Then delete the release branch:

```bash
git push origin --delete release/v1.0.0
```

**Fixes during staging:** commit to the release branch and push. Never merge new work from `develop` into a release branch.

## Hotfixes

1. Roll production back first if the bug is live: `gh workflow run deploy.yml --field environment=production --field rollback=true`.
2. `git switch main && git pull && git switch -c hotfix/v1.0.1`, commit the fix, push. The same pipeline runs, through staging.

## Troubleshooting

- **"Branch must be release/vX.Y.Z":** the branch name decides the version; rename the branch.
- **`production-image` can't find the image:** `main`'s newest commit must be the bot's merge commit of a release or hotfix branch; the image tagged `sha-<that branch's last commit>` must exist in GHCR.
- **The bot can't open or merge the PR:** check the app is installed on this repository with the permissions above, and that `RELEASE_BOT_APP_ID` and `RELEASE_BOT_PRIVATE_KEY` are set.
- **The back-merge PR has conflicts:** resolve them on a branch from the release branch, like any PR into `develop`.
