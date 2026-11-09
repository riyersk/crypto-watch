# CI runner

GitHub-hosted runners are disabled for the organization, so CI runs on a self-hosted runner: a dedicated EC2 instance, `crypto-watch-ci` (t3.medium, Ubuntu 24.04), labeled `ci`. Every CI and pipeline job that isn't on a GPU instance runs here. It also launches and terminates the GPU instances.

It used to share the ops instance with the streamer, Redis and MLflow. That meant every workflow job ran as the user that could read the server's secrets (CoinGecko key, Redis and MLflow passwords), with the ops role's S3 write access and root-equivalent `docker` group membership, and CI jobs competed with the services for memory (a test job was OOM-killed and took the runner down with it). #53 moved it.

## What the runner can reach

| | Access |
|---|---|
| S3 | Read `dvc/` (the `data` check) and `raw/` (training and validation); nothing else, no writes |
| EC2 | Launch and terminate tagged GPU training instances only (`ops/iam/gpu-launcher-policy.json`) |
| MLflow | Over the VPC (`MLFLOW_PRIVATE_URI`) with the `pipeline` account from GitHub secrets |
| Redis, the ops instance's files and secrets | None |

## Setup

On your Mac, from the repo root, in one terminal session:

```bash
aws login --profile crypto-watch
export AWS_PROFILE=crypto-watch AWS_DEFAULT_REGION=us-east-1 AWS_PAGER=""   # no pager: output prints straight through
```

1. **Look up the ops instance's network** (same as the GPU setup):

   ```bash
   read -r OPS_ID VPC_ID SUBNET_ID OPS_SG OPS_IP < <(
     aws ec2 describe-instances --filters "Name=ip-address,Values=52.207.57.127" \
       --query 'Reservations[0].Instances[0].[InstanceId, VpcId, SubnetId, SecurityGroups[0].GroupId, PrivateIpAddress]' \
       --output text)
   echo "$OPS_ID $VPC_ID $SUBNET_ID $OPS_SG $OPS_IP"
   ```

2. **Security group** for the runner: SSH only from your current IP; let it reach MLflow on the ops instance:

   ```bash
   CI_SG=$(aws ec2 create-security-group --group-name crypto-watch-ci \
     --description "crypto-watch CI runner" --vpc-id "$VPC_ID" --query GroupId --output text)
   aws ec2 authorize-security-group-ingress --group-id "$CI_SG" \
     --protocol tcp --port 22 --cidr "$(curl -s https://checkip.amazonaws.com)/32"
   aws ec2 authorize-security-group-ingress --group-id "$OPS_SG" \
     --ip-permissions "IpProtocol=tcp,FromPort=5000,ToPort=5000,UserIdGroupPairs=[{GroupId=$CI_SG,Description=MLflow from CI runner}]"
   ```

3. **Role** with read access to `dvc/` and `raw/`, and the GPU launcher permissions:

   ```bash
   aws iam create-role --role-name crypto-watch-ci \
     --assume-role-policy-document file://ops/iam/ec2-trust-policy.json
   aws iam put-role-policy --role-name crypto-watch-ci --policy-name s3-read \
     --policy-document file://ops/iam/ci-runner-policy.json
   aws iam put-role-policy --role-name crypto-watch-ci --policy-name gpu-launcher \
     --policy-document file://ops/iam/gpu-launcher-policy.json
   aws iam create-instance-profile --instance-profile-name crypto-watch-ci
   aws iam add-role-to-instance-profile --instance-profile-name crypto-watch-ci --role-name crypto-watch-ci
   ```

4. **Launch the instance** (same key pair as the ops instance; 30 GB disk for images and caches):

   ```bash
   AMI=$(aws ssm get-parameter --name /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id \
     --query Parameter.Value --output text)
   KEY=$(aws ec2 describe-instances --instance-ids "$OPS_ID" --query 'Reservations[0].Instances[0].KeyName' --output text)
   sleep 10   # a new instance profile takes a few seconds to become usable
   CI_ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type t3.medium --key-name "$KEY" \
     --subnet-id "$SUBNET_ID" --security-group-ids "$CI_SG" --iam-instance-profile Name=crypto-watch-ci \
     --metadata-options HttpTokens=required \
     --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=30,VolumeType=gp3}' \
     --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=crypto-watch-ci},{Key=Project,Value=crypto-watch}]' \
     --query 'Instances[0].InstanceId' --output text)
   aws ec2 wait instance-running --instance-ids "$CI_ID"
   CI_IP=$(aws ec2 describe-instances --instance-ids "$CI_ID" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
   echo "$CI_ID $CI_IP"
   ```

   Add an SSH alias in `~/.ssh/config` (same key file as `crypto-ops`):

   ```
   Host crypto-ci
     HostName <CI_IP>
     User ubuntu
     IdentityFile /Users/subramanianiyer/Documents/Courses/NCSU/csc519-devops/aws_key.pem
     IdentitiesOnly yes
   ```

   The public IP changes if the instance is stopped and started; attach an Elastic IP if you plan to stop it.

5. **Install and register the runner.** Copy the setup script, get a one-hour registration token, and run it:

   ```bash
   scp ops/ci-runner/setup.sh crypto-ci:
   TOKEN=$(gh api -X POST repos/siyer5_ncstate/crypto-watch/actions/runners/registration-token --jq .token)
   ssh crypto-ci "RUNNER_TOKEN=$TOKEN bash setup.sh"
   ```

   It installs Docker, the AWS CLI, `gh` and a 4 GB swap file, registers the runner as `crypto-watch-ci` with the label `ci`, installs it as a service, and adds the restart override (below). Check from the instance that the role works:

   ```bash
   ssh crypto-ci 'aws sts get-caller-identity --query Arn --output text; aws s3 ls s3://crypto-watch-457663127228/raw/ | head -3'
   ```

6. **Point CI at the new runner:**

   ```bash
   gh variable set CI_RUNNER --body ci
   ```

   From now on, every job runs on `crypto-watch-ci`. Open a PR (or rerun one) and check the jobs' "Runner name".

7. **Retire the old runner on the ops instance** once a full CI run and `gh workflow run ct-model.yml --field device=cpu` have passed on the new one:

   ```bash
   TOKEN=$(gh api -X POST repos/siyer5_ncstate/crypto-watch/actions/runners/remove-token --jq .token)
   ssh crypto-ops "cd ~/actions-runner && sudo ./svc.sh stop && sudo ./svc.sh uninstall && ./config.sh remove --token $TOKEN"
   aws iam delete-role-policy --role-name crypto-watch-ops --policy-name gpu-launcher
   ```

   The ops role keeps only what the streamer, MLflow and backups need (S3 read and write).

## Keep the service running after a job is killed

By default, when the kernel's out-of-memory killer kills any process in the runner's service (for example a test run), systemd stops the **whole service**, and `svc.sh`'s unit doesn't restart it. The runner then stays offline and every job queues until someone restarts it. That happened on 2026-11-06 on the ops instance: the runner was down for 21 minutes.

`setup.sh` installs this override, which keeps the runner alive when a job's process is killed and restarts it if the runner itself dies:

```ini
[Service]
OOMPolicy=continue
Restart=always
RestartSec=10
```

The killed job still fails (and shows in its log), but the next job runs.

## Cost

A t3.medium running all the time is about $30 a month plus its 30 GB disk (~$2.40). Stopping it when you're not working pauses CI; jobs queue until it's back.

## Troubleshooting

- **Jobs queued, nothing running:** `gh api repos/siyer5_ncstate/crypto-watch/actions/runners --jq '.runners[] | {name, status, busy, labels: [.labels[].name]}'`. If `crypto-watch-ci` is offline, check `ssh crypto-ci 'journalctl -u "actions.runner.*" -n 40 --no-pager'` and restart with `ssh crypto-ci 'cd ~/actions-runner && sudo ./svc.sh stop; sudo ./svc.sh start'`.
- **A job ended with exit code 137:** it was killed, almost always for memory. `ssh crypto-ci 'journalctl -k | grep -i "killed process"'` shows what.
- **MLflow unreachable from a job:** check the ops security group still allows port 5000 from `crypto-watch-ci`, and that `MLFLOW_PRIVATE_URI` is the ops instance's private IP.

## Scheduled workflows

GitHub runs this repository's `schedule:` triggers hours late: `ct-model`'s 07:23 UTC run started around 14:10 UTC on consecutive days, and the hourly `cd-model` and `monitor` schedules never started on the day they were added. GitHub only promises schedules on a best-effort basis. So the workflows have no `schedule:` of their own; timers on this instance start them with `gh workflow run`, on time:

| Timer | Starts | When |
|---|---|---|
| `crypto-watch-dispatch-ct-model.timer` | `ct-model.yml` (GPU retraining) | Daily at 07:23 UTC |
| `crypto-watch-dispatch-cd-model.timer` | `cd-model.yml` (shadow evaluation, promotion) | Hourly at :41 |
| `crypto-watch-dispatch-monitor.timer` | `monitor.yml` (retrain on drift) | Hourly at :52 |
| `crypto-watch-dispatch-chaos-weekly.timer` | `chaos.yml` with `scenarios=weekly` (every chaos scenario, issue on failure) | Sunday 08:17 UTC |

Each starts `crypto-watch-dispatch@<workflow>.service` (`ops/scheduler/`), which runs `gh workflow run <workflow>.yml --ref develop`. The runs look like manual ones (event `workflow_dispatch`), and every workflow decides what to do from MLflow, Prometheus and the clock, so a run that has nothing to do just says so.

**The token.** Starting a workflow needs a GitHub token, so this is the one token stored on a machine. It's limited to that: a fine-grained token for this repository only, with **Actions: Read and write** and nothing else (it can start, cancel and re-run workflow runs; it can't read or change code, secrets or settings). It's in `/etc/crypto-watch-dispatch.env` (root only), and the service runs as a throwaway user (`DynamicUser=yes`), so CI jobs on this machine (which run as `ubuntu`) can't read it.

### Setup

1. **Create the token** at <https://github.com/settings/personal-access-tokens/new>:
   - Name `crypto-watch-dispatch`, expiration at the end of the course
   - Resource owner: your account; Repository access: **Only select repositories** → `crypto-watch`
   - Repository permissions: **Actions: Read and write** (Metadata: Read is added automatically). Nothing else.

2. **Store it on the CI runner** (from your Mac, in the repo). `read -s` takes the token without showing it; it goes straight into the root-only file:

   ```bash
   read -s DISPATCH_TOKEN
   printf 'GH_TOKEN=%s\n' "$DISPATCH_TOKEN" | ssh crypto-ci \
     'sudo install -m 600 /dev/null /etc/crypto-watch-dispatch.env && sudo tee /etc/crypto-watch-dispatch.env >/dev/null'
   unset DISPATCH_TOKEN
   ```

3. **Install the timers** (from your Mac, in the repo):

   ```bash
   scp ops/scheduler/crypto-watch-dispatch* crypto-ci:
   ssh crypto-ci 'sudo mv crypto-watch-dispatch* /etc/systemd/system/ && sudo systemctl daemon-reload &&
     sudo systemctl enable --now crypto-watch-dispatch-ct-model.timer crypto-watch-dispatch-cd-model.timer crypto-watch-dispatch-monitor.timer crypto-watch-dispatch-chaos-weekly.timer &&
     systemctl list-timers "crypto-watch-dispatch*" --no-pager'
   ```

   The list shows each timer's next run.

4. **Check one** by starting `monitor` now (it does nothing unless drift is firing):

   ```bash
   ssh crypto-ci 'sudo systemctl start crypto-watch-dispatch@monitor.service && journalctl -u crypto-watch-dispatch@monitor.service -n 3 --no-pager'
   gh run list --workflow monitor.yml --limit 1
   ```

   The journal shows `Created workflow_dispatch event for monitor.yml`, and the run appears on GitHub.

**When the token expires**, the services fail (`journalctl -u 'crypto-watch-dispatch@*'` shows HTTP 401): create a new one and repeat step 2. To pause the schedule, `sudo systemctl stop crypto-watch-dispatch-<workflow>.timer`.
