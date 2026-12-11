# Rebuilding on AWS

Crypto Watch ran on AWS from October to December 2026 and was then shut down. Everything needed to bring it back is in this repository: this page gives the order, and each step links to the runbook with the exact commands. Allow a day.

## What it costs

At us-east-1 on-demand prices, for a 730-hour month:

| | Compute | Disk (gp3, $0.08/GB) | Public IPv4 ($0.005/hour) | Total |
|---|---|---|---|---|
| Ops instance (Redis, MLflow, streamer, Prometheus, Grafana), t3.medium | $30.37 | 30 GB, $2.40 | $3.65 | $36.42 |
| CI runner (self-hosted GitHub Actions runner), t3.medium | $30.37 | 30 GB, $2.40 | $3.65 | $36.42 |
| Staging (the API), t3.small | $15.18 | 20 GB, $1.60 | $3.65 | $20.43 |
| Production (the API), t3.small | $15.18 | 20 GB, $1.60 | $3.65 | $20.43 |
| GPU training, g4dn.xlarge, only while training (about 15 minutes a day) | | | | ~$4 |
| S3, CloudFront (Free plan), data transfer | | | | under $1 |

About $120 a month in all, nearly all of it the four always-on instances. The t3 instances can add CPU-credit charges if they run hot for long stretches, such as during heavy chaos testing.

## Before you start

- An AWS account with an **admin IAM user** (not root), the AWS CLI v2, `gh`, `uv`, and an EC2 key pair in `us-east-1`.
- Your own copy of this repository on GitHub, with **Actions enabled**.
- **Values to change for your account and repository** (search and replace):
  - The S3 bucket `crypto-watch-457663127228` becomes `crypto-watch-<your account id>`. It appears in `.dvc/config`, `.github/workflows/` (`chaos.yml`, `ct-model.yml`, `train.yml`), `ops/systemd/`, `ops/iam/` and `docs/ops/`.
  - The repository `riyersk/crypto-watch` becomes yours, in `ops/scheduler/*.service`, `ops/ci-runner/setup.sh`, the `Dockerfile` label and `docs/ops/`.
  - The runbooks find the ops instance by its old public IP (`52.207.57.127`); use your ops instance's Elastic IP instead.
- Addresses and settings are **GitHub variables**, and passwords and keys are **GitHub secrets**, so no code changes are needed for them. Each runbook sets its own:

  | Set in | Secrets | Variables |
  |---|---|---|
  | [ansible.md](ansible.md) (environments `staging` and `production`) | `DEPLOY_SSH_KEY`, `REDIS_PASSWORD`, `MLFLOW_READER_PASSWORD`, `RELOAD_TOKEN` | `OPS_PRIVATE_IP`, `STAGING_PRIVATE_IP`, `PRODUCTION_PRIVATE_IP` |
  | [ci-runner.md](ci-runner.md) | | `CI_RUNNER` |
  | [gpu.md](gpu.md) | `RUNNER_ADMIN_TOKEN`, `MLFLOW_PIPELINE_PASSWORD` | `GPU_AMI_SSM_PARAM`, `GPU_SECURITY_GROUP_ID`, `GPU_SUBNET_ID`, `MLFLOW_PRIVATE_URI` |
  | [releases.md](releases.md) | `RELEASE_BOT_TOKEN` | |
  | [retraining.md](retraining.md) (optional; defaults work) | | `SHADOW_HOURS`, `TRAIN_ENSEMBLE` and the other `SHADOW_*` thresholds |

## Order

1. **S3 bucket, IAM role and your Mac's credentials:** [aws.md](aws.md), sections 1 to 5.
2. **Restore the data**, right after the bucket exists. With the backup taken at shutdown (a copy of the whole bucket):

   ```bash
   aws s3 sync ~/crypto-watch-backup/s3 s3://crypto-watch-<account id> --only-show-errors
   ```

   That brings back the raw price archive (`raw/`), the training data (`dvc/`), the trained models (`mlflow/`) and the registry's databases (`mlflow-backup/`). Without a backup, start from a fresh 90-day backfill ([archive.md](archive.md)); the archive then grows from there.
3. **Ops instance:** launch a t3.medium, Ubuntu 24.04, 30 GB, with the `crypto-watch-ops` role and an Elastic IP; its security group allows SSH from your IP only. Add `Host crypto-ops` to `~/.ssh/config`. Then, on it:
   1. Redis: [redis.md](redis.md).
   2. MLflow: [mlflow.md](mlflow.md). After setup, follow "Restoring from a backup" on the same page to bring back the registry, with every model version, alias and tag.
   3. The raw archive and the live streamer: [archive.md](archive.md) (needs a CoinGecko Demo API key in `/etc/crypto-watch/archive.env`).
4. **CI runner:** [ci-runner.md](ci-runner.md) (registers itself with your repository), then **GPU training:** [gpu.md](gpu.md).
5. **Staging and production hosts:** [hosts.md](hosts.md), then configure them with **Ansible:** [ansible.md](ansible.md), and do a first **deploy:** [deploy.md](deploy.md).
6. **Releases and branch protection:** [releases.md](releases.md) (the release bot token and the rulesets for `main` and release branches). Protect `develop` in the repository settings: PRs required, with required checks `lint`, `test`, `model-regression`, `docker` and `data`.
7. **Public entry point:** [cloudfront.md](cloudfront.md).
8. **Monitoring:** [monitoring.md](monitoring.md) (Prometheus, Grafana, the drift and accuracy jobs, the MLflow probe).
9. **Model pipeline:** [retraining.md](retraining.md). With the registry restored, production already has a model; otherwise run `ct-model.yml` once by hand. Then install the **scheduled workflows'** timers on the CI runner ([ci-runner.md](ci-runner.md), "Scheduled workflows").
10. **Chaos suite:** [chaos.md](chaos.md). Run the release group once by hand to check staging.

## Checking it end to end

Cut a release from `develop` (`scripts/release.sh`, see [CONTRIBUTING.md](../../CONTRIBUTING.md)). It should pass staging and the chaos gate, reach production, and show its version on the public page and at `/health`.

## Shutting it down again

Back up the bucket first (`aws s3 sync s3://crypto-watch-<account id> ~/crypto-watch-backup/s3`). Then remove CloudFront ([cloudfront.md](cloudfront.md), "Removing it"), terminate the four instances and release their Elastic IPs ([hosts.md](hosts.md), "Tearing down"), and delete the security groups, the IAM roles, instance profiles and policies, the key pair and the bucket (all versions). Revoke the GitHub tokens the setup created (the release bot token, the runner admin token and the dispatch token).
