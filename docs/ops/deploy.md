# Blue/green deploys

`ansible/playbooks/deploy.yml` puts a new image live on staging or production with no downtime and an instant rollback. Each host has two **slots**, `blue` (port 8001) and `green` (port 8002), bound to localhost; Nginx on port 80 sends traffic to the live one.

```
             ┌──────────── host ────────────┐
request ───► │ Nginx :80 ──► live slot      │   e.g. green :8002  (new image)
             │          └ ► backup slot ... │   blue  :8001  (previous image, kept running)
             └──────────────────────────────┘
```

## What a deploy does

1. **Find the idle slot** (`/etc/crypto-watch/active-slot` records the live one).
2. **Start the image there:** log in to GHCR with the run's short-lived token, pull the exact image by digest, run it with the host's settings (`/etc/crypto-watch/app.env`), the model cache, and a 768 MB memory limit; then log out, so no registry credential stays on the host.
3. **Check it before any traffic moves:** `/health` returns 200, which it only does once a model is loaded (it retries for up to 2 minutes while the container loads its model from MLflow), features are fresh, and one live `POST /predict` succeeds. If any check fails, the new container is stopped, traffic stays where it was, and the deploy fails.
4. **Switch:** rewrite Nginx's upstream to the new slot, with the previous slot as a **backup** (Nginx retries there if the live slot can't be reached, and resends a `/predict` that reached a slot which then died, which chaos scenarios 1 and 6 rely on), and reload Nginx. Requests in flight finish on the old slot.
5. **Confirm through Nginx** that `/health` reports the new model.

**Rollback** (`-e rollback=true`) skips steps 1–2: it checks the previous slot (still running) and switches back to it. It takes seconds.

## Running it

From CI (the normal way). When no image is given, the `deploy` workflow first builds this branch's image and pushes it to GHCR:

```bash
gh workflow run deploy.yml --field environment=staging                   # build this branch, deploy
gh workflow run deploy.yml --field environment=staging --field image=ghcr.io/siyer5_ncstate/crypto-watch@sha256:...
gh workflow run deploy.yml --field environment=staging --field rollback=true
gh run watch
```

`cd-code.yml` (#65) will call it with the digest it built, for staging and then production.

From your Mac, with the same environment variables as [ansible.md](ansible.md) (plus `CW_REGISTRY_USER` and `CW_REGISTRY_TOKEN` for a private image):

```bash
cd ansible
uv run ansible-galaxy collection install -r requirements.yml
uv run ansible-playbook playbooks/deploy.yml --limit staging -e image=<image@digest>
```

## Swapping the model without a deploy

A deploy changes the **code** (a new container). A new **model** doesn't need one: `POST /reload` makes the running container fetch whatever its alias now points to, check it (it must load and return valid probabilities on test windows), and swap it in. If the new model fails, it's rejected and the current one keeps serving. `cd-model.yml` calls it on staging when a candidate arrives and on production when it promotes ([retraining.md](retraining.md#after-staging-cd-modelyml)); by hand, on the host:

```bash
ssh crypto-staging 'curl -s -X POST -H "Authorization: Bearer $(sudo sed -n "s/^RELOAD_TOKEN=//p" /etc/crypto-watch/app.env)" localhost/reload; echo'
```

On staging, the same call also reloads the champion (`@production`), which the shadow test compares the candidate with.

## Proving it with a static page first

Before the API, the mechanics can be checked with a plain web page image, which needs no model, features or registry login:

```bash
gh workflow run deploy.yml --field environment=staging \
  --field image=nginxdemos/hello:latest --field check_api=false --field container_port=80
```

Run it twice: the first deploy goes to `blue`, the second to `green` with `blue` as backup. Then:

```bash
ssh crypto-staging 'sudo cat /etc/crypto-watch/active-slot; sudo cat /etc/nginx/conf.d/crypto-watch-upstream.conf; sudo docker ps --format "{{.Names}} {{.Status}} {{.Ports}}"'
curl -s http://<staging public IP>/ | sed 's/<[^>]*>/ /g; s/&nbsp;/ /g' | grep -i -E "server (name|address)"
gh workflow run deploy.yml --field environment=staging --field rollback=true \
  --field check_api=false --field container_port=80
```

The page shows which container answered (its server name and address); after the rollback it's the other one. Commands on the host need `sudo`: the settings folder is root-only, and `ubuntu` isn't in the `docker` group, which would amount to root access. Deploy the real API afterwards and the test containers are replaced.

## Checking a host

```bash
ssh crypto-staging 'sudo cat /etc/crypto-watch/active-slot; sudo docker ps --format "{{.Names}} {{.Status}}"; curl -s localhost/health; echo'
```

## Troubleshooting

- **The new slot failed its checks:** the deploy's log says which check. `ssh crypto-staging 'sudo docker logs crypto-watch-<slot> --tail 50'` shows why (MLflow or Redis unreachable, wrong password, no model under the alias).
- **Features aren't fresh on staging:** the streamer writes the window within minutes of each hour; if it's stale, check the streamer on the ops instance. For a first deploy only, `-e allow_stale_features=true` skips that check and the live prediction.
- **The pull is denied:** the image must be linked to this repository (the Dockerfile's `org.opencontainers.image.source` label does that on the first push), so the run's token can read it.
