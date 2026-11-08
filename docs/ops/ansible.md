# Ansible: configuring staging and production

`ansible/playbooks/configure_env.yml` brings a staging or production host ([hosts.md](hosts.md)) to the state where it can run the API. It's safe to rerun: a second run reports no changes. Deploying the container itself is `deploy.yml` (#64).

| It sets up | Details |
|---|---|
| Docker, Nginx | from Ubuntu's packages, enabled at boot; plus `python3-docker` for the deploy modules |
| App settings | `/etc/crypto-watch/app.env` (root only, mode 600): `MODEL_URI` (`@staging` or `@production`), on staging `CHAMPION_URI` (`@production`, for the shadow test), `RELOAD_TOKEN`, MLflow address and `reader` account, `REDIS_URL`, `MODEL_CACHE_DIR`, `COIN` |
| Model cache | `/var/lib/crypto-watch/models`, owned by the container's user (uid 10001) |
| Nginx site | `/nginx-health` returns 200; everything else goes to the live slot (503 until a container is deployed, see [deploy.md](deploy.md)); Ubuntu's default site off |

Ansible runs from its own locked environment (`ansible/pyproject.toml`), separate from the app's, like the MLflow server. CI checks its lockfile is current and that every playbook parses.

## Where the settings come from

Nothing secret is in the repo. The playbook reads these from the environment, and fails early if any is missing:

| Variable | Source in CI | What |
|---|---|---|
| `CW_OPS_PRIVATE_IP` | repository variable `OPS_PRIVATE_IP` | where Redis and MLflow are |
| `CW_REDIS_PASSWORD` | Environment secret `REDIS_PASSWORD` | Redis password |
| `CW_MLFLOW_READER_PASSWORD` | Environment secret `MLFLOW_READER_PASSWORD` | MLflow `reader` account |
| `CW_RELOAD_TOKEN` | Environment secret `RELOAD_TOKEN` | token `POST /reload` requires |
| `CW_STAGING_HOST`, `CW_PRODUCTION_HOST` | repository variables `STAGING_PRIVATE_IP`, `PRODUCTION_PRIVATE_IP` | where to connect (inside the VPC) |
| SSH key | Environment secret `DEPLOY_SSH_KEY` | the deploy key from [hosts.md](hosts.md) step 2 |

Secrets live in two **GitHub Environments**, `staging` and `production`, so a job only gets them by declaring its environment (and production can later require approval or limit which branches deploy).

## Setup

On your Mac, from the repo root.

1. **Install Ansible's environment** and commit the lockfile it creates:

   ```bash
   (cd ansible && uv add ansible-core)
   ```

2. **Create the environments and set the secrets.** The Redis password is read from the ops instance and piped straight in, never printed; `gh` prompts for the MLflow `reader` password (from your password manager) once per environment: paste it and press Enter.

   ```bash
   for env in staging production; do
     gh api -X PUT "repos/siyer5_ncstate/crypto-watch/environments/$env" >/dev/null
     gh secret set DEPLOY_SSH_KEY --env "$env" < ~/.ssh/crypto-watch-deploy
     ssh crypto-ops "sudo sed -n 's/^requirepass //p' /etc/redis/redis.conf.d-crypto-watch" | tr -d '\n' |
       gh secret set REDIS_PASSWORD --env "$env"
     gh secret set MLFLOW_READER_PASSWORD --env "$env"
     openssl rand -hex 24 | tr -d '\n' | gh secret set RELOAD_TOKEN --env "$env"
   done
   ```

   The reload token is generated and stored without being shown; the pipeline uses it from the secret, so you never need to see it.

3. **Set the addresses** (private IPs from [hosts.md](hosts.md) step 4, or the lookup below):

   ```bash
   aws ec2 describe-instances --filters "Name=tag:Project,Values=crypto-watch" "Name=instance-state-name,Values=running" \
     --query 'Reservations[].Instances[].[Tags[?Key==`Name`].Value | [0], PrivateIpAddress]' --output text
   gh variable set OPS_PRIVATE_IP --body <ops private IP>
   gh variable set STAGING_PRIVATE_IP --body <staging private IP>
   gh variable set PRODUCTION_PRIVATE_IP --body <production private IP>
   ```

## Running it

**From CI** (the normal way). The first command is a dry run that changes nothing:

```bash
gh workflow run configure-env.yml --field environment=staging --field check=true
gh workflow run configure-env.yml --field environment=staging
gh workflow run configure-env.yml --field environment=production
gh run watch
```

**From your Mac**, through your SSH aliases (useful while developing the playbook). `read -s` waits for the MLflow `reader` password: paste it and press Enter.

```bash
cd ansible
export CW_OPS_PRIVATE_IP=<ops private IP>
export CW_REDIS_PASSWORD=$(ssh crypto-ops "sudo sed -n 's/^requirepass //p' /etc/redis/redis.conf.d-crypto-watch")
read -s CW_MLFLOW_READER_PASSWORD && export CW_MLFLOW_READER_PASSWORD
uv run ansible-playbook playbooks/configure_env.yml --limit staging --check --diff
uv run ansible-playbook playbooks/configure_env.yml --limit staging
```

**Settings changes reach the API on its next start.** The container reads `app.env` when it starts, so after a configure run that changed settings, deploy again (or restart the live slot: `ssh crypto-staging 'sudo docker restart crypto-watch-$(sudo cat /etc/crypto-watch/active-slot)'`).

**A brand-new host needs a real run first.** In a dry run, Ansible doesn't really install Docker or Nginx, so the later tasks that use them fail with "Could not find the requested service". After the first real run, dry runs work.

**Check a host:**

```bash
ssh crypto-staging 'systemctl is-active docker nginx; sudo ls -l /etc/crypto-watch/app.env; curl -s localhost/nginx-health; curl -s localhost/'
```

Expect `active` twice, `-rw------- 1 root root`, `ok`, and a 503 ("No API container is reachable") until the first deploy. Run the playbook a second time: the recap should show `changed=0`.
