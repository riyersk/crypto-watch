# MLflow tracking server and model registry

MLflow records every training run (parameters, metrics, the model file) and keeps the **model registry**: numbered versions of the model, with aliases saying which version each environment serves. It runs on the ops instance:

| Piece | Where |
|---|---|
| Server | `crypto-watch-mlflow.service`, port 5000 on the ops instance (reachable only as the security group allows) |
| Runs and registry (metadata) | SQLite, `/var/lib/crypto-watch/mlflow/mlflow.db` |
| Users and permissions | SQLite, `/var/lib/crypto-watch/mlflow/auth.db` (passwords hashed) |
| Model files and other artifacts | `s3://crypto-watch-457663127228/mlflow/`, written and read through the server |
| Backups of both databases | `s3://crypto-watch-457663127228/mlflow-backup/`, daily |

The server has its own locked environment (`ops/mlflow/`), separate from the app's, so MLflow's dependency pins never constrain the app. Clients upload and download artifacts through the server, which uses the instance role, so no client needs S3 credentials. That makes the server the thing to protect: every request needs a login.

## Registry

Registered model: **`crypto-watch-regime`**. Training registers a new version for every run that passes evaluation (#39). Two aliases point at versions:

| Alias | Meaning | Set by |
|---|---|---|
| `staging` | Candidate being checked in staging (health check + shadow test) | The retraining pipeline, after the KS test against `production` passes |
| `production` | The version production serves | The pipeline, after the candidate passes staging |

Services load `models:/crypto-watch-regime@production` (or `@staging`), never a version number, so promoting or rolling back is just moving an alias. Old versions are kept, so a rollback is pointing `production` at the previous version.

## Accounts

MLflow's built-in login (`--app-name basic-auth`). Every authenticated user can read everything (`default_permission = READ`); writing needs a permission on the experiment or registered model, and whoever creates one gets full control of it.

| Account | Can | Used by |
|---|---|---|
| `admin` | Everything, including managing users | You only (password manager) |
| `pipeline` | Log runs, register versions, move aliases | Training and the retraining pipeline (GitHub Actions secrets) |
| `reader` | Read runs and download models | Staging and production servers |

MLflow's permissions can't separate "register a version" from "move an alias": both need edit rights on the registered model. The real line is read versus write, which is what keeps the servers from changing what production serves.

Clients authenticate with environment variables the MLflow client reads itself: `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`.

## Setup

All commands run on the ops instance (`ssh crypto-ops`) after this code is on `develop`.

1. **Install the SQLite command-line tool** (used for backups) and create the data directories:

   ```bash
   sudo apt-get install -y sqlite3
   sudo mkdir -p /var/lib/crypto-watch/mlflow/backup
   sudo chown -R ubuntu:ubuntu /var/lib/crypto-watch/mlflow
   ```

2. **Create the login configuration.** Save the admin password in your password manager when it's printed; it's only needed here and for managing users.

   ```bash
   ADMIN_PASSWORD=$(openssl rand -hex 24); echo "admin password: $ADMIN_PASSWORD"
   sudo install -m 600 -o ubuntu -g ubuntu /dev/null /etc/crypto-watch/mlflow-auth.ini
   cat > /etc/crypto-watch/mlflow-auth.ini <<INI
   [mlflow]
   default_permission = READ
   database_uri = sqlite:////var/lib/crypto-watch/mlflow/auth.db
   admin_username = admin
   admin_password = $ADMIN_PASSWORD
   authorization_function = mlflow.server.auth:authenticate_request_basic_auth
   INI
   sudo install -m 600 -o ubuntu -g ubuntu /dev/null /etc/crypto-watch/mlflow.env
   echo "MLFLOW_FLASK_SERVER_SECRET_KEY=$(openssl rand -hex 32)" > /etc/crypto-watch/mlflow.env
   ```

3. **Install the server environment and start the server:**

   ```bash
   cd /opt/crypto-watch && git pull
   (cd ops/mlflow && ~/.local/bin/uv sync --frozen)
   sudo cp ops/systemd/crypto-watch-mlflow* /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now crypto-watch-mlflow.service crypto-watch-mlflow-backup.timer
   journalctl -u crypto-watch-mlflow.service -n 20 --no-pager
   ```

4. **Create the `pipeline` and `reader` accounts.** Save both passwords in your password manager; `pipeline` goes into GitHub Actions secrets in #39.

   ```bash
   API=http://127.0.0.1:5000/api/2.0/mlflow
   for user in pipeline reader; do
     password=$(openssl rand -hex 24); echo "$user password: $password"
     curl -sf -u "admin:$ADMIN_PASSWORD" -H "Content-Type: application/json" \
       -d "{\"username\": \"$user\", \"password\": \"$password\"}" "$API/users/create" >/dev/null \
       && echo "created $user"
   done
   ```

   `reader` can't write anything, because write permission comes only from creating something or from a grant. `pipeline` creates the experiment and the registered model in #39, which gives it full control of them.

5. **Check that logins are enforced:**

   ```bash
   curl -s http://127.0.0.1:5000/health; echo                                         # OK (no login needed)
   curl -s -o /dev/null -w "%{http_code}\n" "$API/experiments/search?max_results=1"  # 401: no login
   curl -s -o /dev/null -w "%{http_code}\n" -u "admin:$ADMIN_PASSWORD" \
     "$API/experiments/search?max_results=1"                                          # 200
   unset ADMIN_PASSWORD
   ```

6. **Test the backup once:**

   ```bash
   sudo systemctl start crypto-watch-mlflow-backup.service
   aws s3 ls s3://crypto-watch-457663127228/mlflow-backup/      # auth.db and mlflow.db
   ```

## Using it

- **From the ops instance:** `MLFLOW_TRACKING_URI=http://127.0.0.1:5000`, plus a username and password.
- **From the CI runner and GPU instances:** `MLFLOW_TRACKING_URI=http://<ops private IP>:5000` (the `MLFLOW_PRIVATE_URI` variable), with the `pipeline` account.
- **From your Mac:** open a tunnel, then browse to <http://localhost:5001> (log in as `admin`), or set `MLFLOW_TRACKING_URI=http://localhost:5001`. Port 5001 locally because macOS uses 5000 for AirPlay.

  ```bash
  ssh -N -L 5001:127.0.0.1:5000 crypto-ops
  ```

  If the page says "You are not authenticated", the browser hasn't asked for a login yet: the page itself loads without one, but the data it fetches doesn't, and browsers only show the login prompt for pages you open directly. Open <http://localhost:5001/api/2.0/mlflow/experiments/search?max_results=1> once, log in, then go back to <http://localhost:5001>.

## Access from other machines

The server listens on all interfaces, and the ops security group decides who can connect:

- **CI runner** (#53): TCP 5000 from the `crypto-watch-ci` security group, set up in [ci-runner.md](ci-runner.md). It uses the `pipeline` account.
- **GPU runner** (#40): TCP 5000 from the `crypto-watch-gpu` security group, set up in [gpu.md](gpu.md). It uses the `pipeline` account.
- **Staging and production** (#62): TCP 5000 from the `crypto-watch-staging` and `crypto-watch-production` security groups, set up in [hosts.md](hosts.md). They use the read-only `reader` account, through their environment, never baked into an image.

Never allow 5000 from `0.0.0.0/0`. MLflow accepts requests addressed to localhost and private IPs by default (its `Host` header check), so `http://<ops private IP>:5000` works inside the VPC without extra settings. Traffic inside the VPC is plain HTTP, so keep the server off the public internet.

## Restoring from a backup

```bash
sudo systemctl stop crypto-watch-mlflow.service
aws s3 sync s3://crypto-watch-457663127228/mlflow-backup /var/lib/crypto-watch/mlflow/
sudo systemctl start crypto-watch-mlflow.service
```

To restore an older day, list versions with `aws s3api list-object-versions --bucket crypto-watch-457663127228 --prefix mlflow-backup/` and pass `--version-id` to `aws s3api get-object` for each file.
